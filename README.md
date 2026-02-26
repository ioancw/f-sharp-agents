# Lightweight F# LLM Orchestrator

A minimal (~300 lines core + ~150 lines demo) LLM agent loop with tool support, targeting the Anthropic Messages API. Single-file, zero framework, just F# and Thoth.Json.

## Prerequisites

- [.NET 8+ SDK](https://dotnet.microsoft.com/download)
- An Anthropic API key

## Quick Start

```bash
export ANTHROPIC_API_KEY="sk-ant-..."
dotnet fsi orchestrator.fsx
```

The demo boots a REPL with five built-in tools: `read_file`, `write_file`, `list_directory`, `run_shell`, and `current_time`.

## Architecture

```
User input
  │
  ▼
┌─────────────────────┐
│  Agent Loop (recursive)  │
│                     │
│  messages → API call │──► Anthropic Messages API
│       │             │
│  ┌────▼─────┐       │
│  │ TextBlock │→ Done │
│  │ ToolUse  │→ Execute → Append result → Loop
│  └──────────┘       │
└─────────────────────┘
```

## Key Components

| Section         | Lines | Purpose                                    |
|-----------------|-------|--------------------------------------------|
| Core Types      | ~30   | DUs for messages, content blocks, tools    |
| Thoth Codecs    | ~80   | Encode/decode between F# types and JSON    |
| HTTP Client     | ~35   | Thin wrapper around HttpClient             |
| Tool Runner     | ~15   | Dispatch tool calls by name                |
| Agent Loop      | ~55   | Recursive loop with turn limit             |
| ToolBuilder     | ~40   | Helpers to define tools from functions      |
| Demo            | ~90   | Example tools + interactive REPL           |

## Defining Custom Tools

```fsharp
// Simple: single string parameter
let myTool =
    ToolBuilder.singleParam
        "tool_name"
        "What this tool does"
        "param_name"
        "What this parameter is"
        (fun value -> $"Result: {value}")

// No parameters
let timeTool =
    ToolBuilder.noParams
        "get_time"
        "Returns the current time"
        (fun () -> DateTime.Now.ToString())

// Multi-parameter with full control
let complexTool =
    ToolBuilder.custom
        "search"
        "Search for documents"
        [ { Name = "query"; Type = "string"; Description = "Search query"; Required = true }
          { Name = "limit"; Type = "integer"; Description = "Max results"; Required = false } ]
        (fun args ->
            // args is Map<string, JsonValue> — decode what you need
            Ok "results here")
```

## Configuration

```fsharp
let config = {
    ApiKey = "sk-ant-..."
    Model = "claude-sonnet-4-5-20250514"   // or claude-haiku-4-5-20251001 for speed
    SystemPrompt = "You are a helpful assistant."
    Tools = [ myTool; timeTool ]
    MaxTurns = 10       // safety limit on agent loop iterations
    MaxTokens = 4096    // per API call
    Verbose = true      // logs tool calls to stderr
}

let result = Agent.run config "What time is it?" |> Async.RunSynchronously
```

## Extending

**Add a new LLM provider:** Implement a function with the same signature as `AnthropicClient.call` — the agent loop doesn't care about the provider.

**Multi-agent:** One agent can call another as a tool:

```fsharp
let researcherTool =
    ToolBuilder.singleParam "ask_researcher" "Delegate a research question" "question" "The question"
        (fun q -> Agent.run researcherConfig q |> Async.RunSynchronously |> Result.defaultValue "Error")
```

**Streaming:** Replace `httpClient.SendAsync` with a streaming read loop and yield text chunks as they arrive.

## Design Principles

- **Single file** — copy it, modify it, it's yours
- **No framework** — just a recursive function and some types
- **Immutable messages** — conversation history is a list, never mutated
- **Fail loud** — decode errors log raw JSON, tool errors propagate clearly
- **~300 lines of core logic** — the rest is demo and helpers
