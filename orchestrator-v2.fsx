#!/usr/bin/env dotnet fsi

// ============================================================================
// Lightweight F# LLM Orchestrator v2
// Multi-agent routing with Spectre.Console REPL
// Run: dotnet fsi orchestrator-v2.fsx
// ============================================================================

#r "nuget: Thoth.Json.Net, 12.0.0"
#r "nuget: Spectre.Console, 0.49.1"

open System
open System.Net.Http
open System.Text
open Thoth.Json.Net
open Spectre.Console

// ============================================================================
// 1. Core Types
// ============================================================================

type ToolParam = {
    Name: string
    Type: string
    Description: string
    Required: bool
}

type Tool = {
    Name: string
    Description: string
    Parameters: ToolParam list
    Execute: Map<string, JsonValue> -> Result<string, string>
}

type ContentBlock =
    | TextBlock of string
    | ToolUseBlock of id: string * name: string * input: JsonValue

type Message =
    | User of string
    | Assistant of ContentBlock list
    | ToolResult of toolUseId: string * content: string

type ApiResponse = {
    Content: ContentBlock list
    StopReason: string
}

/// What makes an agent an agent: a name, a prompt, tools, and a model.
type AgentDef = {
    Name: string
    Description: string
    SystemPrompt: string
    Tools: Tool list
    Model: string
}

/// Routing decision from the router agent.
type RouteDecision =
    | SingleRoute of agent: string * task: string
    | PipelineRoute of steps: (string * string) list
    | DirectAnswer of text: string

// ============================================================================
// 2. Thoth JSON Codecs
// ============================================================================

module Codecs =

    let contentBlockDecoder: Decoder<ContentBlock> =
        Decode.field "type" Decode.string
        |> Decode.andThen (function
            | "text" ->
                Decode.field "text" Decode.string
                |> Decode.map TextBlock
            | "tool_use" ->
                Decode.object (fun get ->
                    ToolUseBlock(
                        get.Required.Field "id" Decode.string,
                        get.Required.Field "name" Decode.string,
                        get.Required.Field "input" Decode.value
                    ))
            | other ->
                Decode.fail $"Unknown content block type: {other}")

    let apiResponseDecoder: Decoder<ApiResponse> =
        Decode.object (fun get -> {
            Content = get.Required.Field "content" (Decode.list contentBlockDecoder)
            StopReason = get.Required.Field "stop_reason" Decode.string
        })

    let encodeContentBlock = function
        | TextBlock text ->
            Encode.object [
                "type", Encode.string "text"
                "text", Encode.string text
            ]
        | ToolUseBlock (id, name, input) ->
            Encode.object [
                "type", Encode.string "tool_use"
                "id", Encode.string id
                "name", Encode.string name
                "input", input
            ]

    let encodeMessage = function
        | User text ->
            Encode.object [
                "role", Encode.string "user"
                "content", Encode.string text
            ]
        | Assistant blocks ->
            Encode.object [
                "role", Encode.string "assistant"
                "content", blocks |> List.map encodeContentBlock |> Encode.list
            ]
        | ToolResult (toolUseId, content) ->
            Encode.object [
                "role", Encode.string "user"
                "content", Encode.list [
                    Encode.object [
                        "type", Encode.string "tool_result"
                        "tool_use_id", Encode.string toolUseId
                        "content", Encode.string content
                    ]
                ]
            ]

    let encodeToolParam (p: ToolParam) =
        p.Name,
        Encode.object [
            "type", Encode.string p.Type
            "description", Encode.string p.Description
        ]

    let encodeTool (tool: Tool) =
        let required =
            tool.Parameters
            |> List.filter (fun p -> p.Required)
            |> List.map (fun p -> Encode.string p.Name)
        Encode.object [
            "name", Encode.string tool.Name
            "description", Encode.string tool.Description
            "input_schema", Encode.object [
                "type", Encode.string "object"
                "properties", Encode.object (tool.Parameters |> List.map encodeToolParam)
                "required", Encode.list required
            ]
        ]

    /// Decode a route decision from router agent's JSON response.
    let routeDecisionDecoder: Decoder<RouteDecision> =
        Decode.oneOf [
            // Pipeline: { "pipeline": [ { "agent": "...", "task": "..." }, ... ] }
            Decode.field "pipeline" (
                Decode.list (
                    Decode.object (fun get ->
                        get.Required.Field "agent" Decode.string,
                        get.Required.Field "task" Decode.string
                    )))
            |> Decode.map PipelineRoute

            // Single: { "agent": "...", "task": "..." }
            Decode.object (fun get ->
                SingleRoute(
                    get.Required.Field "agent" Decode.string,
                    get.Required.Field "task" Decode.string
                ))

            // Direct: { "direct_answer": "..." }
            Decode.field "direct_answer" Decode.string
            |> Decode.map DirectAnswer
        ]

    let decodeOrLog (decoder: Decoder<'a>) (json: string) =
        match Decode.fromString decoder json with
        | Ok value -> Ok value
        | Error err ->
            let preview = json.[.. min 500 (json.Length - 1)]
            AnsiConsole.MarkupLine $"[red]Decode error:[/] {Markup.Escape(err)}"
            AnsiConsole.MarkupLine $"[dim]{Markup.Escape(preview)}[/]"
            Error err

// ============================================================================
// 3. HTTP Client
// ============================================================================

module AnthropicClient =

    let private baseUrl = "https://api.anthropic.com/v1/messages"

    let call
        (httpClient: HttpClient)
        (apiKey: string)
        (agentDef: AgentDef)
        (messages: Message list)
        (maxTokens: int)
        = async {
            let body =
                Encode.object [
                    "model", Encode.string agentDef.Model
                    "max_tokens", Encode.int maxTokens
                    "system", Encode.string agentDef.SystemPrompt
                    "messages", messages |> List.map Codecs.encodeMessage |> Encode.list
                    if not (List.isEmpty agentDef.Tools) then
                        "tools", agentDef.Tools |> List.map Codecs.encodeTool |> Encode.list
                ]
                |> Encode.toString 0

            use request = new HttpRequestMessage(HttpMethod.Post, baseUrl)
            request.Headers.Add("x-api-key", apiKey)
            request.Headers.Add("anthropic-version", "2023-06-01")
            request.Content <- new StringContent(body, Encoding.UTF8, "application/json")

            let! response = httpClient.SendAsync(request) |> Async.AwaitTask
            let! responseBody = response.Content.ReadAsStringAsync() |> Async.AwaitTask

            if not response.IsSuccessStatusCode then
                return Error $"API error {int response.StatusCode}: {responseBody}"
            else
                return Codecs.decodeOrLog Codecs.apiResponseDecoder responseBody
        }

// ============================================================================
// 4. Tool Execution
// ============================================================================

module ToolRunner =

    let private parseArgs (input: JsonValue) : Map<string, JsonValue> =
        match Decode.fromValue "$" (Decode.keyValuePairs Decode.value) input with
        | Ok pairs -> pairs |> Map.ofList
        | Error _ -> Map.empty

    let execute (tools: Tool list) (name: string) (input: JsonValue) : string =
        match tools |> List.tryFind (fun t -> t.Name = name) with
        | None -> $"Error: unknown tool '{name}'"
        | Some tool ->
            let args = parseArgs input
            match tool.Execute args with
            | Ok result -> result
            | Error err -> $"Error: {err}"

// ============================================================================
// 5. Tool Builders
// ============================================================================

module ToolBuilder =

    let singleParam (name: string) (description: string) (paramName: string) (paramDesc: string) (fn: string -> string) : Tool =
        {
            Name = name
            Description = description
            Parameters = [
                { Name = paramName; Type = "string"; Description = paramDesc; Required = true }
            ]
            Execute = fun args ->
                match args |> Map.tryFind paramName with
                | Some v ->
                    match Decode.fromValue "$" Decode.string v with
                    | Ok s -> try Ok (fn s) with ex -> Error ex.Message
                    | Error _ -> Error $"Parameter '{paramName}' must be a string"
                | None -> Error $"Missing required parameter: {paramName}"
        }

    let noParams (name: string) (description: string) (fn: unit -> string) : Tool =
        {
            Name = name
            Description = description
            Parameters = []
            Execute = fun _ -> try Ok (fn ()) with ex -> Error ex.Message
        }

    let custom (name: string) (description: string) (parameters: ToolParam list) (fn: Map<string, JsonValue> -> Result<string, string>) : Tool =
        {
            Name = name
            Description = description
            Parameters = parameters
            Execute = fn
        }

// ============================================================================
// 6. Spectre.Console UI Helpers
// ============================================================================

module UI =

    let private agentColor (name: string) =
        match name.ToLowerInvariant() with
        | "router"     -> "yellow"
        | "researcher" -> "cyan"
        | "analyst"    -> "green"
        | "coder"      -> "magenta"
        | _            -> "blue"

    /// Print a panel showing an agent's output.
    let agentPanel (agentName: string) (content: string) =
        let color = agentColor agentName
        let panel =
            Panel(Markup.Escape(content))
                .Header($"[bold {color}] {agentName} [/]")
                .Border(BoxBorder.Rounded)
                .BorderStyle(Style.Parse(color))
                .Expand()
        AnsiConsole.Write(panel)
        AnsiConsole.WriteLine()

    /// Print a tool call notification.
    let toolCall (agentName: string) (toolName: string) =
        let color = agentColor agentName
        AnsiConsole.MarkupLine $"  [{color}]{Markup.Escape(agentName)}[/] [dim]calling tool:[/] [bold]{Markup.Escape(toolName)}[/]"

    /// Print a tool result summary.
    let toolResult (toolName: string) (resultLen: int) =
        AnsiConsole.MarkupLine $"  [green]✓[/] [dim]{Markup.Escape(toolName)} returned ({resultLen} chars)[/]"

    /// Print a routing decision.
    let routeInfo (target: string) (task: string) =
        AnsiConsole.MarkupLine $"  [yellow]→[/] Routing to [bold]{Markup.Escape(target)}[/]: [dim]{Markup.Escape(task)}[/]"

    /// Print pipeline info.
    let pipelineInfo (steps: (string * string) list) =
        AnsiConsole.MarkupLine $"  [yellow]Pipeline:[/] {steps |> List.map fst |> String.concat " → "}"
        for (agent, task) in steps do
            AnsiConsole.MarkupLine $"    [dim]•[/] [bold]{Markup.Escape(agent)}[/]: {Markup.Escape(task)}"
        AnsiConsole.WriteLine()

    /// Run an async operation with a spinner.
    let withSpinner (message: string) (work: Async<'a>) : Async<'a> =
        async {
            let mutable result = Unchecked.defaultof<'a>
            do!
                AnsiConsole
                    .Status()
                    .Spinner(Spinner.Known.Dots)
                    .SpinnerStyle(Style.Parse("dim"))
                    .StartAsync(
                        message,
                        fun _ ->
                            task {
                                let! r = work |> Async.StartAsTask
                                result <- r
                            })
                |> Async.AwaitTask
            return result
        }

    /// Print the welcome banner.
    let banner () =
        let rule = Rule("[bold blue] F# LLM Orchestrator v2 [/]").LeftJustified()
        AnsiConsole.Write(rule)
        AnsiConsole.WriteLine()
        AnsiConsole.MarkupLine "[dim]Multi-agent routing with specialist agents.[/]"
        AnsiConsole.MarkupLine "[dim]Type [bold]quit[/] to exit, [bold]agents[/] to list available agents.[/]"
        AnsiConsole.MarkupLine "[dim]Type [bold]@agentname <message>[/] to call a specific agent directly.[/]"
        AnsiConsole.WriteLine()

    /// Print the list of registered agents.
    let listAgents (agents: Map<string, AgentDef>) =
        let table =
            Table()
                .Border(TableBorder.Rounded)
                .AddColumn("[bold]Agent[/]")
                .AddColumn("[bold]Description[/]")
                .AddColumn("[bold]Tools[/]")
                .AddColumn("[bold]Model[/]")
        for kvp in agents do
            let a = kvp.Value
            let color = agentColor a.Name
            let tools =
                if a.Tools.IsEmpty then "[dim]none[/]"
                else a.Tools |> List.map (fun t -> t.Name) |> String.concat ", "
            let modelShort =
                a.Model.Replace("claude-", "").Replace("-20250514", "").Replace("-20251001", "")
            table.AddRow(
                $"[{color}]{Markup.Escape(a.Name)}[/]",
                Markup.Escape(a.Description),
                tools,
                $"[dim]{modelShort}[/]"
            ) |> ignore
        AnsiConsole.Write(table)
        AnsiConsole.WriteLine()

    /// Prompt the user for input.
    let prompt () =
        AnsiConsole.Markup "[bold]>[/] "
        Console.ReadLine()

// ============================================================================
// 7. Agent Runner (single agent execution)
// ============================================================================

module AgentRunner =

    let run
        (httpClient: HttpClient)
        (apiKey: string)
        (agentDef: AgentDef)
        (userInput: string)
        (maxTurns: int)
        (maxTokens: int)
        = async {

            let rec loop (messages: Message list) (turnsLeft: int) = async {
                if turnsLeft = 0 then
                    return Error "Max turns reached."
                else
                    let! apiResult =
                        AnthropicClient.call httpClient apiKey agentDef messages maxTokens
                        |> UI.withSpinner $"  {agentDef.Name} thinking..."

                    match apiResult with
                    | Error err -> return Error err
                    | Ok response ->
                        let toolCalls =
                            response.Content
                            |> List.choose (function
                                | ToolUseBlock (id, name, input) -> Some (id, name, input)
                                | _ -> None)

                        let textParts =
                            response.Content
                            |> List.choose (function
                                | TextBlock t -> Some t
                                | _ -> None)

                        let messages' = messages @ [ Assistant response.Content ]

                        match toolCalls with
                        | [] ->
                            let answer = textParts |> String.concat "\n"
                            return Ok answer

                        | calls ->
                            let toolResults =
                                calls |> List.map (fun (id, name, input) ->
                                    UI.toolCall agentDef.Name name
                                    let result = ToolRunner.execute agentDef.Tools name input
                                    UI.toolResult name result.Length
                                    ToolResult(id, result))

                            return! loop (messages' @ toolResults) (turnsLeft - 1)
            }

            return! loop [ User userInput ] maxTurns
        }

// ============================================================================
// 8. Router: Parses user request, decides which agent(s) to call
// ============================================================================

module Router =

    /// Build the router agent definition dynamically based on registered agents.
    let buildRouterDef (agents: Map<string, AgentDef>) (model: string) : AgentDef =
        let agentDescriptions =
            agents
            |> Map.toList
            |> List.filter (fun (name, _) -> name <> "router")
            |> List.map (fun (name, def) ->
                let tools =
                    if def.Tools.IsEmpty then "no tools (pure reasoning)"
                    else def.Tools |> List.map (fun t -> t.Name) |> String.concat ", "
                $"- {name}: {def.Description} [tools: {tools}]")
            |> String.concat "\n"

        {
            Name = "router"
            Description = "Routes tasks to specialist agents"
            SystemPrompt = $"""You are a task router. Given a user request, decide which specialist agent should handle it.

Available agents:
{agentDescriptions}

Respond with ONLY a JSON object, no other text. Choose one of these formats:

1. Single agent:
   {{"agent": "agent_name", "task": "refined task description"}}

2. Multi-step pipeline (when the task needs multiple agents in sequence):
   {{"pipeline": [{{"agent": "first_agent", "task": "what they should do"}}, {{"agent": "second_agent", "task": "what they should do with the previous results"}}]}}

3. If the question is simple and doesn't need any specialist (e.g. greetings, meta-questions about the system):
   {{"direct_answer": "your brief response"}}

Always prefer single agent routing when possible. Use pipelines only when the task genuinely requires multiple specialists working in sequence."""
            Tools = []
            Model = model
        }

    /// Parse the routing decision from the LLM response text.
    let parseDecision (text: string) : Result<RouteDecision, string> =
        // The router sometimes wraps JSON in markdown code fences
        let cleaned =
            text.Trim()
                .Replace("```json", "").Replace("```", "")
                .Trim()
        Codecs.decodeOrLog Codecs.routeDecisionDecoder cleaned

    /// Route a user request: call the router, then execute the decision.
    let route
        (httpClient: HttpClient)
        (apiKey: string)
        (agents: Map<string, AgentDef>)
        (routerModel: string)
        (userInput: string)
        (maxTurns: int)
        (maxTokens: int)
        = async {

            let routerDef = buildRouterDef agents routerModel

            // Step 1: Ask the router where to send this
            let! routerResult =
                AgentRunner.run httpClient apiKey routerDef userInput 1 maxTokens

            match routerResult with
            | Error err -> return Error $"Router error: {err}"
            | Ok routerText ->
                match parseDecision routerText with
                | Error err -> return Error $"Could not parse routing decision: {err}"
                | Ok decision ->
                    match decision with
                    | DirectAnswer text ->
                        UI.agentPanel "router" text
                        return Ok text

                    | SingleRoute (agentName, task) ->
                        UI.routeInfo agentName task
                        AnsiConsole.WriteLine()

                        match agents |> Map.tryFind agentName with
                        | None ->
                            let msg = $"Unknown agent: {agentName}"
                            UI.agentPanel "router" msg
                            return Error msg
                        | Some agentDef ->
                            let! result =
                                AgentRunner.run httpClient apiKey agentDef task maxTurns maxTokens
                            match result with
                            | Ok answer ->
                                UI.agentPanel agentName answer
                                return Ok answer
                            | Error err -> return Error err

                    | PipelineRoute steps ->
                        UI.pipelineInfo steps
                        let mutable context = ""
                        let mutable lastResult = Ok ""

                        for (agentName, task) in steps do
                            match lastResult with
                            | Error _ -> () // skip remaining steps
                            | Ok _ ->
                                match agents |> Map.tryFind agentName with
                                | None ->
                                    lastResult <- Error $"Unknown agent in pipeline: {agentName}"
                                | Some agentDef ->
                                    // Give each agent the accumulated context
                                    let fullTask =
                                        if String.IsNullOrEmpty(context) then task
                                        else $"{task}\n\nContext from previous steps:\n{context}"

                                    UI.routeInfo agentName task
                                    let! result =
                                        AgentRunner.run httpClient apiKey agentDef fullTask maxTurns maxTokens
                                    match result with
                                    | Ok answer ->
                                        UI.agentPanel agentName answer
                                        context <- context + $"\n\n[{agentName}]:\n{answer}"
                                        lastResult <- Ok answer
                                    | Error err ->
                                        lastResult <- Error err

                        return lastResult
        }

// ============================================================================
// 9. Built-in Tools
// ============================================================================

module Tools =

    open System.IO
    open System.Diagnostics

    let readFile =
        ToolBuilder.singleParam
            "read_file"
            "Read the contents of a file at the given path."
            "path" "The file path to read"
            (fun path -> File.ReadAllText(path))

    let writeFile =
        ToolBuilder.custom
            "write_file"
            "Write content to a file at the given path."
            [
                { Name = "path"; Type = "string"; Description = "File path"; Required = true }
                { Name = "content"; Type = "string"; Description = "Content to write"; Required = true }
            ]
            (fun args ->
                let getString key =
                    args |> Map.tryFind key
                    |> Option.bind (fun v -> Decode.fromValue "$" Decode.string v |> Result.toOption)
                match getString "path", getString "content" with
                | Some path, Some content ->
                    File.WriteAllText(path, content)
                    Ok $"Written {content.Length} chars to {path}"
                | _ -> Error "Missing 'path' or 'content'")

    let listDirectory =
        ToolBuilder.singleParam
            "list_directory"
            "List files and directories at the given path."
            "path" "Directory path"
            (fun path ->
                let entries = [
                    yield! Directory.GetDirectories(path) |> Array.map (fun d -> $"[DIR]  {Path.GetFileName(d)}")
                    yield! Directory.GetFiles(path) |> Array.map (fun f -> $"[FILE] {Path.GetFileName(f)}")
                ]
                String.Join("\n", entries))

    let runShell =
        ToolBuilder.singleParam
            "run_shell"
            "Execute a shell command and return stdout."
            "command" "Shell command to run"
            (fun command ->
                let psi = ProcessStartInfo("/bin/bash", $"-c \"{command}\"")
                psi.RedirectStandardOutput <- true
                psi.RedirectStandardError <- true
                psi.UseShellExecute <- false
                use proc = Process.Start(psi)
                let output = proc.StandardOutput.ReadToEnd()
                let err = proc.StandardError.ReadToEnd()
                proc.WaitForExit()
                if String.IsNullOrWhiteSpace(err) then output.Trim()
                else $"{output.Trim()}\n[STDERR] {err.Trim()}")

    let currentTime =
        ToolBuilder.noParams
            "current_time"
            "Get the current date and time."
            (fun () -> DateTime.Now.ToString("yyyy-MM-dd HH:mm:ss zzz"))

    let calculate =
        ToolBuilder.singleParam
            "calculate"
            "Evaluate a mathematical expression (using bc)."
            "expression" "Math expression, e.g. '2.5 * 3.14'"
            (fun expr ->
                let psi = ProcessStartInfo("/bin/bash", $"""-c "echo '{expr}' | bc -l" """)
                psi.RedirectStandardOutput <- true
                psi.UseShellExecute <- false
                use proc = Process.Start(psi)
                let output = proc.StandardOutput.ReadToEnd()
                proc.WaitForExit()
                output.Trim())

// ============================================================================
// 10. Agent Registry: Define your specialist agents here
// ============================================================================

module Registry =

    let sonnet = "claude-sonnet-4-5-20250514"
    let haiku = "claude-haiku-4-5-20251001"

    let agents: Map<string, AgentDef> =
        [
            "researcher", {
                Name = "researcher"
                Description = "Gathers information from the filesystem and shell. Reads files, lists directories, runs commands."
                SystemPrompt =
                    "You are a research assistant. Your job is to gather information using your tools. \
                     Be thorough — read files, list directories, run commands as needed. \
                     Return your findings as clear, factual text. \
                     Do not analyse or make recommendations — just report what you find."
                Tools = [ Tools.readFile; Tools.listDirectory; Tools.runShell; Tools.currentTime ]
                Model = sonnet
            }

            "analyst", {
                Name = "analyst"
                Description = "Analyses information and data. Produces structured analysis with conclusions. Pure reasoning, no tools."
                SystemPrompt =
                    "You are an analyst. You receive information and produce structured analysis. \
                     Identify key patterns, draw conclusions, and make recommendations. \
                     Work only with the information you're given — do not speculate beyond the data. \
                     Be concise and actionable."
                Tools = []
                Model = sonnet
            }

            "coder", {
                Name = "coder"
                Description = "Writes, runs, and debugs code. Can create files and execute shell commands."
                SystemPrompt =
                    "You are a coding assistant. Write clean, well-commented code. \
                     Use the shell to test your code when possible. \
                     If writing to files, use descriptive filenames. \
                     Explain what your code does briefly."
                Tools = [ Tools.readFile; Tools.writeFile; Tools.runShell; Tools.listDirectory ]
                Model = sonnet
            }

            "calculator", {
                Name = "calculator"
                Description = "Performs mathematical calculations and numeric analysis."
                SystemPrompt =
                    "You are a calculator assistant. Use the calculate tool to evaluate expressions. \
                     Show your working. Be precise with numbers."
                Tools = [ Tools.calculate ]
                Model = haiku
            }
        ]
        |> Map.ofList

// ============================================================================
// 11. Main REPL
// ============================================================================

module Main =

    let run () = async {
        let apiKey =
            Environment.GetEnvironmentVariable("ANTHROPIC_API_KEY")
            |> Option.ofObj
            |> Option.defaultWith (fun () ->
                AnsiConsole.MarkupLine "[red]Error:[/] Set ANTHROPIC_API_KEY environment variable."
                exit 1
                "")

        use httpClient = new HttpClient()
        httpClient.Timeout <- TimeSpan.FromSeconds(120.0)

        let agents = Registry.agents
        let routerModel = Registry.haiku
        let maxTurns = 10
        let maxTokens = 4096

        UI.banner ()

        let rec repl () = async {
            let input = UI.prompt ()

            match input with
            | null | "quit" | "exit" ->
                AnsiConsole.MarkupLine "[dim]Goodbye![/]"

            | "agents" ->
                UI.listAgents agents
                return! repl ()

            | "" ->
                return! repl ()

            | input when input.StartsWith("@") ->
                // Direct agent call: @agentname message
                let parts = input.[1..].Split(' ', 2)
                if parts.Length < 2 then
                    AnsiConsole.MarkupLine "[red]Usage:[/] @agentname <message>"
                    return! repl ()
                else
                    let agentName = parts.[0].ToLowerInvariant()
                    let message = parts.[1]
                    match agents |> Map.tryFind agentName with
                    | None ->
                        AnsiConsole.MarkupLine $"[red]Unknown agent:[/] {Markup.Escape(agentName)}"
                        AnsiConsole.MarkupLine $"[dim]Available: {agents |> Map.toList |> List.map fst |> String.concat ", "}[/]"
                    | Some agentDef ->
                        AnsiConsole.MarkupLine $"  [dim]Direct call to[/] [bold]{Markup.Escape(agentName)}[/]"
                        AnsiConsole.WriteLine()
                        let! result =
                            AgentRunner.run httpClient apiKey agentDef message maxTurns maxTokens
                        match result with
                        | Ok answer -> UI.agentPanel agentName answer
                        | Error err -> AnsiConsole.MarkupLine $"[red]Error:[/] {Markup.Escape(err)}"
                    return! repl ()

            | input ->
                // Auto-route via the router agent
                let! result =
                    Router.route httpClient apiKey agents routerModel input maxTurns maxTokens
                match result with
                | Ok _ -> ()
                | Error err -> AnsiConsole.MarkupLine $"[red]Error:[/] {Markup.Escape(err)}"
                AnsiConsole.WriteLine()
                return! repl ()
        }

        do! repl ()
    }

// ============================================================================
// Entry point
// ============================================================================

Main.run () |> Async.RunSynchronously
