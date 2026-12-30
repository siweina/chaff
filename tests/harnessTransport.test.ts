import { assert, assertEquals, assertRejects } from "@std/assert";
import {
  createHarnessPair,
  doNothingToolName,
  type HarnessServerMessage,
  type HistoryEvent,
  injectAccessHistory,
  injectOutputEvent,
  injectRunAbortSignal,
  isHarnessTurnError,
  learnSkillToolName,
  parseHarnessClientMessage,
  parseHarnessServerMessage,
  participantUtteranceTurn,
  runAgent,
  tool,
  z,
} from "../mod.ts";
import {
  buildCliHarnessCommand,
  detectCliHarness,
  parseCliHarnessLine,
  startHarnessMcpServer,
  supportedCliHarnesses,
} from "../harness.ts";

Deno.test("harness transport executes chaff tools, streams chunks, commits checkpoint, and resumes delta on turn 2", async () => {
  const { agent, runner } = createHarnessPair();
  const history: HistoryEvent[] = [
    participantUtteranceTurn({ name: "Alice", text: "What is 6 * 7?" }),
  ];
  const receivedStarts: HarnessServerMessage[] = [];
  const receivedCommits: HarnessServerMessage[] = [];
  const streamed: string[] = [];

  const unsub = runner.onMessage(async (msg) => {
    if (msg.type === "turn.commit") {
      receivedCommits.push(msg);
      return;
    }
    if (msg.type !== "turn.start") return;
    receivedStarts.push(msg);
    const { turnId } = msg.payload;
    if (receivedStarts.length === 1) {
      await runner.send({
        type: "tool.call",
        turnId,
        callId: "call_1",
        name: "multiply",
        args: { a: 6, b: 7 },
      });
    } else {
      await runner.send({ type: "stream.chunk", turnId, text: "Still " });
      await runner.send({ type: "stream.chunk", turnId, text: "42!" });
      await runner.send({
        type: "turn.done",
        turnId,
        text: "Still 42!",
        threadId: "thread_1",
      });
    }
  });

  const unsubResults = runner.onMessage(async (msg) => {
    if (msg.type !== "tool.result") return;
    assertEquals(msg.callId, "call_1");
    assertEquals(msg.result, "42");
    await runner.send({
      type: "stream.chunk",
      turnId: msg.turnId,
      text: "The answer is 42.",
    });
    await runner.send({
      type: "turn.done",
      turnId: msg.turnId,
      text: "The answer is 42.",
      threadId: "thread_1",
    });
  });

  const multiplyTool = tool({
    name: "multiply",
    description: "Multiply two numbers",
    parameters: z.object({ a: z.number(), b: z.number() }),
    handler: ({ a, b }) => Promise.resolve(String(a * b)),
  });

  const runTurn = () =>
    injectAccessHistory(() => Promise.resolve([...history]))(
      injectOutputEvent((event) => {
        history.push(event);
        return Promise.resolve();
      })(() =>
        runAgent({
          prompt: "You are a concise math assistant.",
          tools: [multiplyTool],
          maxIterations: 5,
          timezoneIANA: "UTC",
          onStreamChunk: (chunk) => {
            streamed.push(chunk);
          },
          transport: {
            kind: "harness",
            endpoint: agent,
            conversationKey: "conv-math-1",
          },
        })
      ),
    )();

  await runTurn();

  assertEquals(
    history.map((e) => e.type),
    ["participant_utterance", "tool_call", "tool_result", "own_utterance"],
  );
  assertEquals(
    history[3].type === "own_utterance" ? history[3].text : "",
    "The answer is 42.",
  );
  assertEquals(receivedCommits.length, 1);
  const firstCommitHash = receivedCommits[0].type === "turn.commit"
    ? receivedCommits[0].checkpointHash
    : "";
  assert(firstCommitHash.length > 0);

  history.push(
    participantUtteranceTurn({ name: "Alice", text: "Are you sure?" }),
  );
  await runTurn();

  assertEquals(receivedStarts.length, 2);
  const secondStart = receivedStarts[1];
  assert(secondStart.type === "turn.start");
  assertEquals(secondStart.payload.prefixHash, firstCommitHash);
  assert(secondStart.payload.deltaHistoryText.includes("Are you sure?"));
  assert(!secondStart.payload.deltaHistoryText.includes("What is 6 * 7?"));
  assertEquals(streamed.join(""), "The answer is 42.Still 42!");

  unsub();
  unsubResults();
});

Deno.test("harness transport handles do_nothing silence and inline learn_skill instructions", async () => {
  const { agent, runner } = createHarnessPair();
  const history: HistoryEvent[] = [
    participantUtteranceTurn({ name: "Bob", text: "Just talking to Alice" }),
  ];

  const toolResults: string[] = [];
  const unsub = runner.onMessage(async (msg) => {
    if (msg.type === "turn.start") {
      await runner.send({
        type: "tool.call",
        turnId: msg.payload.turnId,
        callId: "skill_1",
        name: learnSkillToolName,
        args: { skillName: "weather" },
      });
    } else if (msg.type === "tool.result" && msg.callId === "skill_1") {
      toolResults.push(msg.result ?? "");
      await runner.send({
        type: "tool.call",
        turnId: msg.turnId,
        callId: "silent_1",
        name: doNothingToolName,
        args: { reason: "not addressed" },
      });
    } else if (msg.type === "tool.result" && msg.callId === "silent_1") {
      await runner.send({
        type: "turn.done",
        turnId: msg.turnId,
        text: "ignored fallback text",
        doNothing: true,
      });
    }
  });

  await injectAccessHistory(() => Promise.resolve([...history]))(
    injectOutputEvent((event) => {
      history.push(event);
      return Promise.resolve();
    })(() =>
      runAgent({
        prompt: "You are a group chat assistant.",
        tools: [],
        skills: [
          {
            name: "weather",
            description: "Forecast helper",
            instructions: "Always report temperatures in Celsius.",
            tools: [],
          },
        ],
        maxIterations: 5,
        timezoneIANA: "UTC",
        transport: {
          kind: "harness",
          endpoint: agent,
          conversationKey: "conv-group-1",
        },
      })
    ),
  )();

  assert(toolResults[0].includes("Always report temperatures in Celsius."));
  assert(history.some((e) => e.type === "do_nothing"));
  assert(!history.some((e) => e.type === "own_utterance"));

  unsub();
});

Deno.test("harness transport forwards abort signal and rejects with HarnessTurnError", async () => {
  const { agent, runner } = createHarnessPair();
  const aborts: string[] = [];
  const controller = new AbortController();

  const unsub = runner.onMessage((msg) => {
    if (msg.type === "turn.start") {
      controller.abort();
    }
    if (msg.type === "turn.abort") {
      aborts.push(msg.turnId);
    }
  });

  const error = await assertRejects(() =>
    injectAccessHistory(() =>
      Promise.resolve([participantUtteranceTurn({ name: "Ada", text: "Hi" })])
    )(
      injectOutputEvent(() => Promise.resolve())(
        injectRunAbortSignal(() => controller.signal)(() =>
          runAgent({
            prompt: "Assistant",
            tools: [],
            maxIterations: 3,
            timezoneIANA: "UTC",
            transport: {
              kind: "harness",
              endpoint: agent,
              conversationKey: "conv-abort",
            },
          })
        ),
      ),
    )()
  );

  assert(isHarnessTurnError(error));
  assertEquals(error.harnessErrorKind, "aborted");
  assertEquals(aborts.length, 1);
  unsub();
});

Deno.test("MCP server serves tools/list and tools/call over Streamable HTTP and rejects bad paths", async () => {
  const handle = await startHarnessMcpServer({
    tools: [
      {
        name: "echo_tool",
        description: "Echo input",
        inputSchema: {
          type: "object",
          properties: { value: { type: "string" } },
          required: ["value"],
        },
      },
    ],
    onToolCall: (name, args) =>
      Promise.resolve({ text: `${name}:${String(args.value ?? "")}` }),
  });

  try {
    const badPathRes = await fetch(new URL("/mcp/wrong", handle.url), {
      method: "POST",
      body: "{}",
    });
    assertEquals(badPathRes.status, 404);
    await badPathRes.body?.cancel();

    const discoverRes = await fetch(handle.url, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        jsonrpc: "2.0",
        id: 0,
        method: "server/discover",
      }),
    });
    assertEquals(discoverRes.status, 200);
    assertEquals((await discoverRes.json()).id, 0);

    const initRes = await fetch(handle.url, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        jsonrpc: "2.0",
        id: 1,
        method: "initialize",
        params: { protocolVersion: "2025-11-25" },
      }),
    });
    const initJson = await initRes.json();
    assertEquals(initJson.result.protocolVersion, "2025-11-25");

    const notifRes = await fetch(handle.url, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        jsonrpc: "2.0",
        method: "notifications/initialized",
      }),
    });
    assertEquals(notifRes.status, 202);
    await notifRes.body?.cancel();

    const listRes = await fetch(handle.url, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ jsonrpc: "2.0", id: 2, method: "tools/list" }),
    });
    const listJson = await listRes.json();
    assertEquals(listJson.result.tools.length, 1);
    assertEquals(listJson.result.tools[0].name, "echo_tool");

    const callRes = await fetch(handle.url, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        jsonrpc: "2.0",
        id: 3,
        method: "tools/call",
        params: { name: "echo_tool", arguments: { value: "hello" } },
      }),
    });
    const callJson = await callRes.json();
    assertEquals(callJson.result.content[0].text, "echo_tool:hello");
  } finally {
    await handle.close();
  }
});

Deno.test("buildCliHarnessCommand and parseCliHarnessLine support agy, claude, codex, and opencode", () => {
  assertEquals([...supportedCliHarnesses], [
    "agy",
    "claude",
    "codex",
    "opencode",
  ]);

  assertEquals(
    detectCliHarness(
      "auto",
      (bin) => (bin === "codex" ? "/usr/bin/codex" : null),
    ),
    "codex",
  );
  assertEquals(detectCliHarness("opencode", () => null), "opencode");

  const agyFresh = buildCliHarnessCommand({
    harness: "agy",
    prompt: "hello",
    mcpUrl: "http://127.0.0.1:9999/mcp/tok",
    agyPluginDir: "/tmp/plug",
    cwd: "/tmp/sandbox",
    model: "Gemini Helium (Low)",
    effort: "low",
    allowLocalTools: false,
  });
  assertEquals(agyFresh.cwd, "/tmp/sandbox");
  assert(agyFresh.args.includes("--add-dir"));
  assert(agyFresh.args.includes("--print=hello"));
  assert(agyFresh.args.includes("--effort"));

  const agyLocal = buildCliHarnessCommand({
    harness: "agy",
    prompt: "hello",
    mcpUrl: "http://127.0.0.1:9999/mcp/tok",
    agyPluginDir: "/tmp/plug",
    cwd: "/work",
    threadId: "conv-1",
    allowLocalTools: true,
  });
  assertEquals(agyLocal.cwd, "/work");
  assert(agyLocal.args.includes("--add-dir"));
  assert(agyLocal.args.includes("--conversation"));

  const claudeLocked = buildCliHarnessCommand({
    harness: "claude",
    prompt: "hello",
    mcpUrl: "http://127.0.0.1:9999/mcp/tok",
    mcpConfigPath: "/tmp/mcp.json",
    cwd: "/tmp/plug",
    threadId: "ses-1",
    allowLocalTools: false,
  });
  assert(claudeLocked.args.includes("--strict-mcp-config"));
  assert(claudeLocked.args.includes("--tools"));
  assert(claudeLocked.args.includes("--resume"));

  const codexResume = buildCliHarnessCommand({
    harness: "codex",
    prompt: "hello",
    mcpUrl: "http://127.0.0.1:9999/mcp/tok",
    cwd: "/tmp/plug",
    threadId: "thr-1",
    allowLocalTools: false,
  });
  assertEquals(codexResume.args.slice(0, 3), ["exec", "resume", "thr-1"]);
  assertEquals(codexResume.stdin, "hello");
  assert(codexResume.args.includes("--skip-git-repo-check"));
  assert(codexResume.args.some((a) => a.includes("mcp_servers.chaff.url")));

  const opencodeCmd = buildCliHarnessCommand({
    harness: "opencode",
    prompt: "hello",
    mcpUrl: "http://127.0.0.1:9999/mcp/tok",
    cwd: "/tmp/plug",
    threadId: "ses_abc",
    allowLocalTools: false,
  });
  assert(opencodeCmd.args.includes("--session"));
  assert(opencodeCmd.env?.OPENCODE_CONFIG_CONTENT?.includes("127.0.0.1:9999"));

  assertEquals(
    parseCliHarnessLine(
      "agy",
      JSON.stringify({
        event: "result",
        result: {
          conversation_id: "c1",
          status: "SUCCESS",
          response: "hi",
          usage: { input_tokens: 10, output_tokens: 5, cache_read_tokens: 8 },
        },
      }),
    ),
    {
      threadId: "c1",
      finalText: "hi",
      usage: {
        inputTokens: 10,
        outputTokens: 5,
        cachedTokens: 8,
        harness: "agy",
      },
    },
  );

  assertEquals(
    parseCliHarnessLine(
      "claude",
      JSON.stringify({
        type: "result",
        session_id: "s1",
        result: "hello from claude",
        usage: {
          input_tokens: 20,
          output_tokens: 7,
          cache_read_input_tokens: 12,
        },
      }),
    ),
    {
      threadId: "s1",
      finalText: "hello from claude",
      usage: {
        inputTokens: 20,
        outputTokens: 7,
        cachedTokens: 12,
        harness: "claude",
      },
    },
  );

  assertEquals(
    parseCliHarnessLine(
      "codex",
      JSON.stringify({
        type: "item.completed",
        thread_id: "t1",
        item: { type: "agent_message", text: "hello from codex" },
      }),
    ),
    {
      threadId: "t1",
      textDelta: "hello from codex",
      finalText: "hello from codex",
    },
  );

  assertEquals(
    parseCliHarnessLine(
      "opencode",
      JSON.stringify({
        type: "text",
        sessionID: "ses_1",
        part: { type: "text", text: "hello from opencode" },
      }),
    ),
    {
      threadId: "ses_1",
      textDelta: "hello from opencode",
      finalText: "hello from opencode",
    },
  );
});

Deno.test("protocol parsers validate server and client messages cleanly", () => {
  const startMsg = parseHarnessServerMessage({
    type: "turn.start",
    payload: {
      turnId: "t1",
      conversationKey: "c1",
      systemPrompt: "sys",
      timezoneIANA: "UTC",
      fullHistoryText: "hi",
      deltaHistoryText: "hi",
      prefixHash: "",
      tools: [
        {
          name: "ping",
          description: "Ping",
          inputSchema: { type: "object", properties: {} },
        },
      ],
    },
  });
  assert(startMsg?.type === "turn.start");
  assertEquals(startMsg.payload.tools.length, 1);

  const doneMsg = parseHarnessClientMessage({
    type: "turn.done",
    turnId: "t1",
    text: "pong",
    usage: { inputTokens: 1, outputTokens: 2, harness: "agy" },
  });
  assert(doneMsg?.type === "turn.done");
  assertEquals(doneMsg.text, "pong");
  assertEquals(parseHarnessClientMessage({ type: "unknown" }), null);
});
