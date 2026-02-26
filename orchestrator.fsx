#!/usr/bin/env dotnet fsi

// ============================================================================
// Lightweight LLM Orchestrator in F#
// A minimal agent loop with tool support, targeting the Anthropic Messages API.
// Run: dotnet fsi orchestrator.fsx
// ============================================================================

#r "nuget: Thoth.Json.Net, 12.0.0"
#r "nuget: FSharp.SystemTextJson, 1.3.13"

open System
open System.Net.Http
open System.Text
open Thoth.Json.Net

// ============================================================================
// 1. Core Types
// ============================================================================

/// A tool parameter definition for JSON schema generation.
type ToolParam = {
    Name: string
    Type: string
    Description: string
    Required: bool
}

/// A tool that the agent can invoke.
type Tool = {
    Name: string
    Description: string
    Parameters: ToolParam list
    Execute: Map<string, JsonValue> -> Result<string, string>
}

/// Content blocks returned by the API.
type ContentBlock =
    | TextBlock of string
    | ToolUseBlock of id: string * name: string * input: JsonValue

/// A message in the conversation history.
type Message =
    | User of string
    | Assistant of ContentBlock list
    | ToolResult of toolUseId: string * content: string

/// Parsed API response.
type ApiResponse = {
    Content: ContentBlock list
    StopReason: string
}

// ============================================================================
// 2. Thoth JSON Codecs
// ============================================================================

module Codecs =

    // -- Decoders (API response → F# types) --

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

    // -- Encoders (F# types → API request JSON) --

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

    /// Decode with logging on failure.
    let decodeOrLog (decoder: Decoder<'a>) (json: string) =
        match Decode.fromString decoder json with
        | Ok value -> Ok value
        | Error err ->
            let preview = json.[.. min 500 (json.Length - 1)]
            eprintfn $"[DECODE ERROR] {err}\n[RAW] {preview}"
            Error err

// ============================================================================
// 3. HTTP Client for Anthropic Messages API
// ============================================================================

module AnthropicClient =

    let private baseUrl = "https://api.anthropic.com/v1/messages"

    let call
        (httpClient: HttpClient)
        (apiKey: string)
        (model: string)
        (systemPrompt: string)
        (messages: Message list)
        (tools: Tool list)
        (maxTokens: int)
        = async {
            let body =
                Encode.object [
                    "model", Encode.string model
                    "max_tokens", Encode.int maxTokens
                    "system", Encode.string systemPrompt
                    "messages", messages |> List.map Codecs.encodeMessage |> Encode.list
                    if not (List.isEmpty tools) then
                        "tools", tools |> List.map Codecs.encodeTool |> Encode.list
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

    /// Parse a JsonValue map from the tool_use input object.
    let private parseArgs (input: JsonValue) : Map<string, JsonValue> =
        match Decode.fromValue "$" (Decode.keyValuePairs Decode.value) input with
        | Ok pairs -> pairs |> Map.ofList
        | Error _ -> Map.empty

    /// Look up and execute a tool call.
    let execute (tools: Tool list) (name: string) (input: JsonValue) : string =
        match tools |> List.tryFind (fun t -> t.Name = name) with
        | None -> $"Error: unknown tool '{name}'"
        | Some tool ->
            let args = parseArgs input
            match tool.Execute args with
            | Ok result -> result
            | Error err -> $"Error: {err}"

// ============================================================================
// 5. The Agent Loop
// ============================================================================

type AgentConfig = {
    ApiKey: string
    Model: string
    SystemPrompt: string
    Tools: Tool list
    MaxTurns: int
    MaxTokens: int
    Verbose: bool
}

module AgentConfig =
    let defaults = {
        ApiKey = ""
        Model = "claude-sonnet-4-5-20250514"
        SystemPrompt = "You are a helpful assistant."
        Tools = []
        MaxTurns = 10
        MaxTokens = 4096
        Verbose = false
    }

module Agent =

    let run (config: AgentConfig) (userInput: string) = async {
        use httpClient = new HttpClient()
        httpClient.Timeout <- TimeSpan.FromSeconds(120.0)

        let log msg =
            if config.Verbose then eprintfn $"[AGENT] {msg}"

        let rec loop (messages: Message list) (turnsLeft: int) = async {
            if turnsLeft = 0 then
                return Error "Max turns reached without a final answer."
            else
                log $"Turn {config.MaxTurns - turnsLeft + 1}/{config.MaxTurns}"

                let! apiResult =
                    AnthropicClient.call
                        httpClient
                        config.ApiKey
                        config.Model
                        config.SystemPrompt
                        messages
                        config.Tools
                        config.MaxTokens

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

                    // Append the assistant's full response to history
                    let messages' = messages @ [ Assistant response.Content ]

                    match toolCalls with
                    | [] ->
                        // No tool calls — we have the final answer
                        let answer = textParts |> String.concat "\n"
                        log $"Final answer received ({answer.Length} chars)"
                        return Ok answer

                    | calls ->
                        // Execute each tool and append results
                        let toolResults =
                            calls |> List.map (fun (id, name, input) ->
                                log $"Calling tool: {name}"
                                let result = ToolRunner.execute config.Tools name input
                                log $"Tool result ({result.Length} chars): {result.[.. min 100 (result.Length - 1)]}"
                                ToolResult(id, result))

                        let messages'' = messages' @ toolResults
                        return! loop messages'' (turnsLeft - 1)
        }

        return! loop [ User userInput ] config.MaxTurns
    }

// ============================================================================
// 6. Helper: Build tools from simple functions
// ============================================================================

module ToolBuilder =

    /// Create a tool with a single string parameter.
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

    /// Create a tool with no parameters.
    let noParams (name: string) (description: string) (fn: unit -> string) : Tool =
        {
            Name = name
            Description = description
            Parameters = []
            Execute = fun _ -> try Ok (fn ()) with ex -> Error ex.Message
        }

    /// Create a tool with custom parameters and a raw args handler.
    let custom (name: string) (description: string) (parameters: ToolParam list) (fn: Map<string, JsonValue> -> Result<string, string>) : Tool =
        {
            Name = name
            Description = description
            Parameters = parameters
            Execute = fn
        }

// ============================================================================
// 7. Example: A working demo with shell and file tools
// ============================================================================

module Demo =

    open System.IO
    open System.Diagnostics

    let readFileTool =
        ToolBuilder.singleParam
            "read_file"
            "Read the contents of a file at the given path."
            "path"
            "The file path to read"
            (fun path -> File.ReadAllText(path))

    let writeFileTool =
        ToolBuilder.custom
            "write_file"
            "Write content to a file at the given path."
            [
                { Name = "path"; Type = "string"; Description = "The file path to write to"; Required = true }
                { Name = "content"; Type = "string"; Description = "The content to write"; Required = true }
            ]
            (fun args ->
                let getString key =
                    args |> Map.tryFind key
                    |> Option.bind (fun v -> Decode.fromValue "$" Decode.string v |> Result.toOption)
                match getString "path", getString "content" with
                | Some path, Some content ->
                    File.WriteAllText(path, content)
                    Ok $"Written {content.Length} chars to {path}"
                | _ -> Error "Missing 'path' or 'content' parameter")

    let listDirectoryTool =
        ToolBuilder.singleParam
            "list_directory"
            "List files and directories at the given path."
            "path"
            "The directory path to list"
            (fun path ->
                let entries =
                    [   yield! Directory.GetDirectories(path) |> Array.map (fun d -> $"[DIR]  {Path.GetFileName(d)}")
                        yield! Directory.GetFiles(path) |> Array.map (fun f -> $"[FILE] {Path.GetFileName(f)}") ]
                String.Join("\n", entries))

    let shellTool =
        ToolBuilder.singleParam
            "run_shell"
            "Execute a shell command and return the output."
            "command"
            "The shell command to run"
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

    let currentTimeTool =
        ToolBuilder.noParams
            "current_time"
            "Get the current date and time."
            (fun () -> DateTime.Now.ToString("yyyy-MM-dd HH:mm:ss zzz"))

    let allTools = [
        readFileTool
        writeFileTool
        listDirectoryTool
        shellTool
        currentTimeTool
    ]

    let runDemo () = async {
        let apiKey =
            Environment.GetEnvironmentVariable("ANTHROPIC_API_KEY")
            |> Option.ofObj
            |> Option.defaultWith (fun () ->
                eprintfn "Set ANTHROPIC_API_KEY environment variable to run the demo."
                exit 1
                "")

        let config = {
            AgentConfig.defaults with
                ApiKey = apiKey
                SystemPrompt =
                    "You are a helpful assistant with access to the local filesystem and shell. \
                     Use your tools to answer questions. Be concise."
                Tools = allTools
                Verbose = true
        }

        printfn "Lightweight F# LLM Orchestrator"
        printfn "================================"
        printfn "Type a message (or 'quit' to exit).\n"

        let rec repl () = async {
            printf "> "
            let input = Console.ReadLine()
            match input with
            | null | "quit" | "exit" ->
                printfn "Goodbye!"
            | "" ->
                return! repl ()
            | input ->
                let! result = Agent.run config input
                match result with
                | Ok answer ->
                    printfn $"\n{answer}\n"
                | Error err ->
                    eprintfn $"\n[ERROR] {err}\n"
                return! repl ()
        }

        do! repl ()
    }

// ============================================================================
// Entry point
// ============================================================================

Demo.runDemo () |> Async.RunSynchronously
