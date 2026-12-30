import { Buffer } from "node:buffer";
import { type ChildProcess, spawn } from "node:child_process";
import { randomUUID } from "node:crypto";
import { existsSync, statSync } from "node:fs";
import { mkdir, mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { homedir, tmpdir } from "node:os";
import { delimiter, dirname, join } from "node:path";
import process from "node:process";
import { isRecord } from "./agent.ts";
import { startHarnessMcpServer } from "./harnessMcpServer.ts";
import {
  createHarnessPair,
  type HarnessEndpoint,
  type HarnessErrorKind,
  type HarnessRunnerEndpoint,
  type HarnessServerMessage,
  type HarnessTurnStartPayload,
  type HarnessUsage,
  isSupportedCliHarness,
  stableHash,
  type SupportedCliHarness,
  supportedCliHarnesses,
} from "./harnessProtocol.ts";

export type CliHarnessCommandSpec = {
  bin: string;
  args: string[];
  cwd: string;
  stdin?: string;
  env?: Record<string, string>;
};

export type ParsedCliHarnessEvent = {
  threadId?: string;
  textDelta?: string;
  finalText?: string;
  thinkingDelta?: string;
  usage?: HarnessUsage;
  error?: string;
};

export type HarnessSessionEntry = {
  threadId: string;
  checkpointHash: string;
  harness: SupportedCliHarness;
  model?: string;
};

export type HarnessRunnerOptions = {
  harness?: SupportedCliHarness | "auto";
  model?: string;
  effort?: string;
  cwd?: string;
  allowLocalTools?: boolean;
  maxConcurrency?: number;
  turnTimeoutMs?: number;
  sessionStatePath?: string;
  onLog?: (line: string) => void;
};

const isExecutableFile = (filePath: string): boolean => {
  try {
    return existsSync(filePath) && statSync(filePath).isFile();
  } catch {
    return false;
  }
};

const candidateBinDirs = (
  bin: string,
  env: Record<string, string | undefined>,
): string[] => {
  const home = env.HOME || env.USERPROFILE || homedir();
  const pathDirs = (env.PATH || "").split(delimiter).filter(Boolean);
  const bunInstall = env.BUN_INSTALL || join(home, ".bun");
  const extras = [
    join(home, ".local", "bin"),
    join(bunInstall, "bin"),
    ...(bin === "claude"
      ? [join(home, ".claude", "local"), join(home, ".claude", "bin")]
      : []),
    ...(bin === "opencode" ? [join(home, ".opencode", "bin")] : []),
    ...(process.platform === "darwin"
      ? ["/opt/homebrew/bin", "/usr/local/bin"]
      : ["/usr/local/bin"]),
  ];
  return Array.from(new Set([...pathDirs, ...extras]));
};

export const findCliExecutable = (
  bin: string,
  env: Record<string, string | undefined> = process.env,
): string | null => {
  const suffixes = process.platform === "win32"
    ? ["", ".exe", ".cmd", ".bat"]
    : [""];
  const dirs = candidateBinDirs(bin, env);
  const match = dirs.flatMap((dir) =>
    suffixes.map((ext) => join(dir, `${bin}${ext}`))
  ).find(isExecutableFile);
  return match ?? null;
};

export const detectCliHarness = (
  requested?: string,
  whichFn: (bin: string) => string | null = findCliExecutable,
): SupportedCliHarness | null => {
  const clean = (requested ?? "auto").trim().toLowerCase();
  if (clean && clean !== "auto") {
    if (!isSupportedCliHarness(clean)) {
      throw new Error(
        `Unsupported harness "${requested}". Supported: auto, ${
          supportedCliHarnesses.join(", ")
        }.`,
      );
    }
    return clean;
  }
  return supportedCliHarnesses.find((h) => whichFn(h) !== null) ?? null;
};

const envWithBinDir = (
  resolvedBin: string,
  extraEnv?: Record<string, string>,
): Record<string, string> => {
  const base = Object.fromEntries(
    Object.entries(process.env).filter(
      (entry): entry is [string, string] => typeof entry[1] === "string",
    ),
  );
  const binDir = dirname(resolvedBin);
  const currentPath = base.PATH ?? "";
  const nextPath = binDir && binDir !== "." && !currentPath.includes(binDir)
    ? `${binDir}${delimiter}${currentPath}`
    : currentPath;
  return { ...base, PATH: nextPath, ...(extraEnv ?? {}) };
};

export const buildHarnessTurnPrompt = (
  payload: HarnessTurnStartPayload,
  isResume: boolean,
  allowLocalTools: boolean,
): string => {
  const localPolicy = allowLocalTools
    ? "You may use both the MCP tools exposed by the `chaff` server and local workspace tools when helpful."
    : "ONLY use the MCP tools exposed by the `chaff` server. Do NOT run local shell commands, read local files, or mention local workspace paths.";
  if (isResume) {
    return [
      "New incoming conversation update. Continue acting strictly as the assistant persona defined earlier.",
      localPolicy,
      "If you have nothing to say, call the `do_nothing` tool on the `chaff` MCP server instead of replying with filler.",
      "Reply ONLY with the exact message to deliver to the participant(s).",
      ...(payload.turnContext
        ? [`\nTurn context:\n${payload.turnContext}`]
        : []),
      `\nNew events:\n${payload.deltaHistoryText}`,
    ].join("\n");
  }
  return [
    "You are acting as the conversational assistant defined below, NOT as a coding CLI agent.",
    localPolicy,
    "When you need actions, lookups, or to stay silent, use the tools provided by the `chaff` MCP server (call `do_nothing` if you should remain silent).",
    "Reply ONLY with the exact message to send to the participant(s) — no meta-commentary or tool-use narration.",
    `\nTimezone: ${payload.timezoneIANA}`,
    `\n--- ASSISTANT INSTRUCTIONS ---\n${payload.systemPrompt}\n--- END INSTRUCTIONS ---`,
    ...(payload.conversationContext
      ? [
        `\n--- CONVERSATION CONTEXT ---\n${payload.conversationContext}\n--- END CONVERSATION CONTEXT ---`,
      ]
      : []),
    ...(payload.turnContext
      ? [
        `\n--- TURN CONTEXT ---\n${payload.turnContext}\n--- END TURN CONTEXT ---`,
      ]
      : []),
    `\n--- CONVERSATION HISTORY ---\n${
      payload.fullHistoryText || payload.deltaHistoryText
    }\n--- END HISTORY ---`,
    "\nRespond to the latest incoming message(s) now.",
  ].join("\n");
};

export const buildCliHarnessCommand = ({
  harness,
  bin,
  prompt,
  mcpUrl,
  mcpConfigPath,
  agyPluginDir,
  cwd,
  threadId,
  model,
  effort,
  allowLocalTools,
}: {
  harness: SupportedCliHarness;
  bin?: string;
  prompt: string;
  mcpUrl: string;
  mcpConfigPath?: string;
  agyPluginDir?: string;
  cwd: string;
  threadId?: string;
  model?: string;
  effort?: string;
  allowLocalTools: boolean;
}): CliHarnessCommandSpec => {
  if (harness === "agy") {
    const useAddDir = Boolean(agyPluginDir && cwd !== agyPluginDir);
    const args = [
      "--dangerously-skip-permissions",
      "--output-format",
      "stream-json",
      ...(model ? ["--model", model] : []),
      ...(effort ? ["--effort", effort] : []),
      ...(threadId ? ["--conversation", threadId] : []),
      ...(useAddDir && agyPluginDir ? ["--add-dir", agyPluginDir] : []),
      `--print=${prompt}`,
    ];
    return {
      bin: bin ?? "agy",
      args,
      cwd,
    };
  }

  if (harness === "claude") {
    const args = [
      "-p",
      prompt,
      "--output-format",
      "stream-json",
      "--verbose",
      "--permission-mode",
      "bypassPermissions",
      ...(mcpConfigPath ? ["--mcp-config", mcpConfigPath] : []),
      ...(!allowLocalTools ? ["--strict-mcp-config", "--tools", ""] : []),
      ...(model ? ["--model", model] : []),
      ...(threadId ? ["--resume", threadId] : []),
    ];
    return { bin: bin ?? "claude", args, cwd };
  }

  if (harness === "codex") {
    const mcpOverride = `mcp_servers.chaff.url=${JSON.stringify(mcpUrl)}`;
    const sharedFlags = [
      "-c",
      mcpOverride,
      ...(model ? ["--model", model] : []),
      "--json",
      ...(allowLocalTools ? ["--full-auto"] : ["--sandbox", "read-only"]),
      "--skip-git-repo-check",
      "-",
    ];
    const args = threadId
      ? ["exec", "resume", threadId, ...sharedFlags]
      : ["exec", ...sharedFlags];
    return { bin: bin ?? "codex", args, cwd, stdin: prompt };
  }

  const opencodeConfig = JSON.stringify({
    mcp: {
      chaff: {
        type: "remote",
        url: mcpUrl,
        enabled: true,
      },
    },
  });
  const args = [
    "run",
    "--format",
    "json",
    "--auto",
    "--standalone",
    ...(model ? ["--model", model] : []),
    ...(threadId ? ["--session", threadId] : []),
    prompt,
  ];
  return {
    bin: bin ?? "opencode",
    args,
    cwd,
    env: { OPENCODE_CONFIG_CONTENT: opencodeConfig },
  };
};

const optNum = (value: unknown): number | undefined =>
  typeof value === "number" && Number.isFinite(value) ? value : undefined;

const optStr = (value: unknown): string | undefined =>
  typeof value === "string" && value.length > 0 ? value : undefined;

const pickThreadId = (obj: Record<string, unknown>): string | undefined => {
  const candidates = [
    obj,
    ...(isRecord(obj.result) ? [obj.result] : []),
    ...(isRecord(obj.step_update) ? [obj.step_update] : []),
    ...(isRecord(obj.init) ? [obj.init] : []),
  ];
  const keys = [
    "conversation_id",
    "conversationId",
    "session_id",
    "sessionId",
    "sessionID",
    "thread_id",
    "threadId",
  ];
  return candidates
    .flatMap((c) => keys.map((k) => optStr(c[k])))
    .find((v): v is string => v !== undefined);
};

const parseUsageObject = (
  harness: SupportedCliHarness,
  raw: Record<string, unknown>,
  model?: string,
): HarnessUsage => {
  const cacheObj = isRecord(raw.cache) ? raw.cache : undefined;
  const inputTokens = optNum(raw.input_tokens) ?? optNum(raw.input);
  const outputTokens = optNum(raw.output_tokens) ?? optNum(raw.output);
  const cachedTokens = optNum(raw.cache_read_tokens) ??
    optNum(raw.cache_read_input_tokens) ??
    optNum(raw.cached_input_tokens) ??
    optNum(raw.cached_tokens) ??
    optNum(cacheObj?.read);
  const thinkingTokens = optNum(raw.thinking_tokens) ?? optNum(raw.reasoning);
  return {
    ...(inputTokens !== undefined ? { inputTokens } : {}),
    ...(outputTokens !== undefined ? { outputTokens } : {}),
    ...(cachedTokens !== undefined ? { cachedTokens } : {}),
    ...(thinkingTokens !== undefined ? { thinkingTokens } : {}),
    ...(model ? { model } : {}),
    harness,
  };
};

export const parseCliHarnessLine = (
  harness: SupportedCliHarness,
  line: string,
): ParsedCliHarnessEvent | null => {
  const trimmed = line.trim();
  if (!trimmed.startsWith("{")) return null;
  const parsed: unknown = (() => {
    try {
      return JSON.parse(trimmed);
    } catch {
      return null;
    }
  })();
  if (!isRecord(parsed)) return null;
  const threadId = pickThreadId(parsed);

  if (harness === "agy") {
    if (parsed.event === "init" && isRecord(parsed.init)) {
      return {
        ...(threadId ? { threadId } : {}),
        ...(optStr(parsed.init.model)
          ? { usage: { harness, model: optStr(parsed.init.model) } }
          : {}),
      };
    }
    if (parsed.event === "step_update" && isRecord(parsed.step_update)) {
      const su = parsed.step_update;
      const textDelta = typeof su.text_delta === "string"
        ? su.text_delta
        : undefined;
      const thinkingDelta = typeof su.thinking_delta === "string"
        ? su.thinking_delta
        : undefined;
      const usage = isRecord(su.usage)
        ? parseUsageObject(harness, su.usage)
        : undefined;
      return {
        ...(threadId ? { threadId } : {}),
        ...(textDelta ? { textDelta } : {}),
        ...(thinkingDelta ? { thinkingDelta } : {}),
        ...(usage ? { usage } : {}),
      };
    }
    if (parsed.event === "result" && isRecord(parsed.result)) {
      const res = parsed.result;
      const isError = res.status === "ERROR" || res.status === "FAILED";
      const finalText = typeof res.response === "string"
        ? res.response
        : undefined;
      const usage = isRecord(res.usage)
        ? parseUsageObject(harness, res.usage)
        : undefined;
      return {
        ...(threadId ? { threadId } : {}),
        ...(finalText !== undefined ? { finalText } : {}),
        ...(usage ? { usage } : {}),
        ...(isError
          ? { error: optStr(res.error) ?? finalText ?? "agy turn failed" }
          : {}),
      };
    }
    return threadId ? { threadId } : null;
  }

  if (harness === "claude") {
    if (parsed.type === "assistant" && isRecord(parsed.message)) {
      const content = Array.isArray(parsed.message.content)
        ? parsed.message.content
        : [];
      const textParts = content
        .filter((b): b is Record<string, unknown> =>
          isRecord(b) && b.type === "text" && typeof b.text === "string"
        )
        .map((b) => String(b.text));
      const thinkingParts = content
        .filter((b): b is Record<string, unknown> =>
          isRecord(b) && b.type === "thinking" && typeof b.thinking === "string"
        )
        .map((b) => String(b.thinking));
      const usage = isRecord(parsed.message.usage)
        ? parseUsageObject(
          harness,
          parsed.message.usage,
          optStr(parsed.message.model),
        )
        : undefined;
      return {
        ...(threadId ? { threadId } : {}),
        ...(textParts.length > 0 ? { textDelta: textParts.join("") } : {}),
        ...(thinkingParts.length > 0
          ? { thinkingDelta: thinkingParts.join("") }
          : {}),
        ...(usage ? { usage } : {}),
      };
    }
    if (parsed.type === "result") {
      const finalText = typeof parsed.result === "string"
        ? parsed.result
        : undefined;
      const usage = isRecord(parsed.usage)
        ? parseUsageObject(harness, parsed.usage)
        : undefined;
      const isError = parsed.is_error === true;
      return {
        ...(threadId ? { threadId } : {}),
        ...(finalText !== undefined ? { finalText } : {}),
        ...(usage ? { usage } : {}),
        ...(isError
          ? { error: finalText ?? optStr(parsed.error) ?? "claude turn failed" }
          : {}),
      };
    }
    return threadId ? { threadId } : null;
  }

  if (harness === "codex") {
    if (parsed.type === "item.completed" && isRecord(parsed.item)) {
      const item = parsed.item;
      if (item.type === "agent_message" && typeof item.text === "string") {
        return {
          ...(threadId ? { threadId } : {}),
          textDelta: item.text,
          finalText: item.text,
        };
      }
      if (item.type === "reasoning" && typeof item.text === "string") {
        return {
          ...(threadId ? { threadId } : {}),
          thinkingDelta: item.text,
        };
      }
    }
    if (parsed.type === "turn.completed" && isRecord(parsed.usage)) {
      return {
        ...(threadId ? { threadId } : {}),
        usage: parseUsageObject(harness, parsed.usage),
      };
    }
    if (parsed.type === "turn.failed" || parsed.type === "error") {
      const errMsg = optStr(parsed.message) ??
        (isRecord(parsed.error) ? optStr(parsed.error.message) : undefined) ??
        "codex turn failed";
      return { ...(threadId ? { threadId } : {}), error: errMsg };
    }
    return threadId ? { threadId } : null;
  }

  const part = isRecord(parsed.part) ? parsed.part : parsed;
  const partType = optStr(part.type) ?? optStr(parsed.type);
  if (partType === "text" && typeof part.text === "string") {
    return {
      ...(threadId ? { threadId } : {}),
      textDelta: part.text,
      finalText: part.text,
    };
  }
  if (partType === "reasoning" && typeof part.text === "string") {
    return {
      ...(threadId ? { threadId } : {}),
      thinkingDelta: part.text,
    };
  }
  if (
    (partType === "step-finish" || parsed.type === "step_finish") &&
    isRecord(part.tokens)
  ) {
    return {
      ...(threadId ? { threadId } : {}),
      usage: parseUsageObject(harness, part.tokens),
    };
  }
  if (parsed.type === "error") {
    const errMsg = optStr(parsed.message) ??
      (isRecord(parsed.error) ? optStr(parsed.error.message) : undefined) ??
      "opencode turn failed";
    return { ...(threadId ? { threadId } : {}), error: errMsg };
  }
  return threadId ? { threadId } : null;
};

const classifyCliFailure = (
  detail: string,
): { kind: HarnessErrorKind; isMissingThread: boolean } => {
  const lower = detail.toLowerCase();
  const isMissingThread =
    /no such (?:session|conversation|thread)|session .*not found|conversation .*not found|invalid (?:session|conversation|thread)|location not found/i
      .test(detail);
  if (/quota|usage limit|spend limit|daily limit|weekly limit/i.test(lower)) {
    return { kind: "quota", isMissingThread };
  }
  if (/rate limit|429|too many requests/i.test(lower)) {
    return { kind: "rate_limit", isMissingThread };
  }
  if (/timed out|timeout/i.test(lower)) {
    return { kind: "timeout", isMissingThread };
  }
  return { kind: "error", isMissingThread };
};

const stableSandboxDirForConversation = async (
  conversationKey: string,
): Promise<string> => {
  const dir = join(
    tmpdir(),
    "chaff-harness-sandboxes",
    stableHash(conversationKey),
  );
  await mkdir(dir, { recursive: true });
  return dir;
};

const prepareHarnessFiles = async (
  harness: SupportedCliHarness,
  mcpUrl: string,
  conversationKey: string,
): Promise<{
  sandboxDir: string;
  cleanupPaths: string[];
  mcpConfigPath?: string;
  agyPluginDir?: string;
}> => {
  const sandboxDir = await stableSandboxDirForConversation(conversationKey);
  if (harness === "agy") {
    const tempDir = await mkdtemp(join(tmpdir(), "chaff-agy-plugin-"));
    const pluginDir = join(tempDir, ".agents", "plugins", "chaff-bridge");
    await mkdir(pluginDir, { recursive: true });
    await writeFile(
      join(pluginDir, "plugin.json"),
      JSON.stringify({ name: "chaff-bridge" }),
    );
    await writeFile(
      join(pluginDir, "mcp_config.json"),
      JSON.stringify({ mcpServers: { chaff: { url: mcpUrl } } }),
    );
    return {
      sandboxDir,
      cleanupPaths: [tempDir],
      agyPluginDir: tempDir,
    };
  }
  if (harness === "claude") {
    const tempDir = await mkdtemp(join(tmpdir(), "chaff-claude-mcp-"));
    const mcpConfigPath = join(tempDir, "mcp.json");
    await writeFile(
      mcpConfigPath,
      JSON.stringify({
        mcpServers: {
          chaff: { type: "http", url: mcpUrl },
        },
      }),
    );
    return { sandboxDir, cleanupPaths: [tempDir], mcpConfigPath };
  }
  return { sandboxDir, cleanupPaths: [] };
};

const loadSessionCache = async (
  filePath?: string,
): Promise<Map<string, HarnessSessionEntry>> => {
  if (!filePath || !existsSync(filePath)) return new Map();
  try {
    const raw = JSON.parse(await readFile(filePath, "utf8"));
    if (!isRecord(raw)) return new Map();
    const entries = Object.entries(raw).filter((
      entry,
    ): entry is [string, HarnessSessionEntry] =>
      isRecord(entry[1]) &&
      typeof entry[1].threadId === "string" &&
      typeof entry[1].checkpointHash === "string" &&
      typeof entry[1].harness === "string" &&
      isSupportedCliHarness(entry[1].harness)
    );
    return new Map(entries);
  } catch {
    return new Map();
  }
};

const saveSessionCache = async (
  filePath: string | undefined,
  cache: Map<string, HarnessSessionEntry>,
): Promise<void> => {
  if (!filePath) return;
  try {
    await mkdir(dirname(filePath), { recursive: true });
    await writeFile(
      filePath,
      JSON.stringify(Object.fromEntries(cache.entries()), null, 2),
    );
  } catch {
    // ignore session cache persistence errors
  }
};

type PendingToolCall = {
  turnId: string;
  resolve: (outcome: { text: string; isError?: boolean }) => void;
};

type ActiveTurnHandle = {
  abort: (reason?: string) => void;
};

export const attachHarnessRunner = (
  runnerEndpoint: HarnessRunnerEndpoint,
  opts: HarnessRunnerOptions = {},
): { stop: () => void } => {
  const pendingTools = new Map<string, PendingToolCall>();
  const activeTurns = new Map<string, ActiveTurnHandle>();
  const conversationQueues = new Map<string, Promise<void>>();
  const pendingCommits = new Map<
    string,
    { threadId: string; harness: SupportedCliHarness; model?: string }
  >();
  const sessionCachePromise = loadSessionCache(opts.sessionStatePath);

  const maxConcurrency = Math.max(1, opts.maxConcurrency ?? 3);
  const concurrencyState = { inFlight: 0, waiters: [] as Array<() => void> };
  const acquireSlot = async (): Promise<() => void> => {
    if (concurrencyState.inFlight >= maxConcurrency) {
      await new Promise<void>((resolve) => {
        concurrencyState.waiters.push(resolve);
      });
    }
    concurrencyState.inFlight += 1;
    return () => {
      concurrencyState.inFlight = Math.max(0, concurrencyState.inFlight - 1);
      const next = concurrencyState.waiters.shift();
      next?.();
    };
  };

  const runCliOnce = async ({
    harness,
    resolvedBin,
    payload,
    mcpUrl,
    threadId,
    allowLocalTools,
    model,
    effort,
    onAbortReady,
  }: {
    harness: SupportedCliHarness;
    resolvedBin: string;
    payload: HarnessTurnStartPayload;
    mcpUrl: string;
    threadId?: string;
    allowLocalTools: boolean;
    model?: string;
    effort?: string;
    onAbortReady: (killFn: () => void) => void;
  }): Promise<{
    exitCode: number;
    threadId?: string;
    finalText: string;
    stderr: string;
    usage?: HarnessUsage;
    errorText?: string;
  }> => {
    const files = await prepareHarnessFiles(
      harness,
      mcpUrl,
      payload.conversationKey,
    );
    const prompt = buildHarnessTurnPrompt(
      payload,
      Boolean(threadId),
      allowLocalTools,
    );
    const cmdSpec = buildCliHarnessCommand({
      harness,
      bin: resolvedBin,
      prompt,
      mcpUrl,
      mcpConfigPath: files.mcpConfigPath,
      agyPluginDir: files.agyPluginDir,
      cwd: allowLocalTools ? (opts.cwd ?? process.cwd()) : files.sandboxDir,
      threadId,
      model,
      effort,
      allowLocalTools,
    });

    const child: ChildProcess = spawn(cmdSpec.bin, cmdSpec.args, {
      cwd: cmdSpec.cwd,
      env: envWithBinDir(resolvedBin, cmdSpec.env),
      stdio: ["pipe", "pipe", "pipe"],
    });

    const killChild = () => {
      if (child.killed) return;
      child.kill("SIGTERM");
      setTimeout(() => {
        if (!child.killed) child.kill("SIGKILL");
      }, 3000);
    };
    onAbortReady(killChild);

    if (cmdSpec.stdin !== undefined && child.stdin) {
      child.stdin.write(cmdSpec.stdin);
      child.stdin.end();
    } else {
      child.stdin?.end();
    }

    const resultState = {
      buffer: "",
      stderr: "",
      threadId: threadId,
      streamedChunks: [] as string[],
      finalText: undefined as string | undefined,
      usage: undefined as HarnessUsage | undefined,
      errorText: undefined as string | undefined,
    };

    const handleLine = (line: string) => {
      const event = parseCliHarnessLine(harness, line);
      if (!event) return;
      if (event.threadId) resultState.threadId = event.threadId;
      if (event.usage) {
        resultState.usage = { ...(resultState.usage ?? {}), ...event.usage };
      }
      if (event.thinkingDelta) {
        void runnerEndpoint.send({
          type: "stream.thinking",
          turnId: payload.turnId,
          text: event.thinkingDelta,
        });
      }
      if (event.textDelta) {
        resultState.streamedChunks.push(event.textDelta);
        void runnerEndpoint.send({
          type: "stream.chunk",
          turnId: payload.turnId,
          text: event.textDelta,
        });
      }
      if (event.finalText !== undefined) {
        resultState.finalText = harness === "opencode"
          ? [resultState.finalText, event.finalText].filter(Boolean).join("")
          : event.finalText;
      }
      if (event.error) {
        resultState.errorText = event.error;
      }
    };

    child.stdout?.on("data", (chunk: Uint8Array | string) => {
      resultState.buffer += typeof chunk === "string"
        ? chunk
        : Buffer.from(chunk).toString("utf8");
      const lines = resultState.buffer.split(/\r?\n/);
      resultState.buffer = lines.pop() ?? "";
      lines.forEach(handleLine);
    });

    child.stderr?.on("data", (chunk: Uint8Array | string) => {
      resultState.stderr += typeof chunk === "string"
        ? chunk
        : Buffer.from(chunk).toString("utf8");
    });

    const timeoutMs = opts.turnTimeoutMs ?? 300_000;
    const timeoutHandle = timeoutMs > 0
      ? setTimeout(() => {
        resultState.errorText = `CLI harness timed out after ${timeoutMs}ms`;
        killChild();
      }, timeoutMs)
      : undefined;

    try {
      const exitCode = await new Promise<number>((resolve, reject) => {
        child.once("error", reject);
        child.once("close", (code) => resolve(code ?? 1));
      });
      if (resultState.buffer.trim()) {
        handleLine(resultState.buffer);
      }
      const finalText = resultState.finalText !== undefined
        ? resultState.finalText
        : resultState.streamedChunks.join("");
      return {
        exitCode,
        threadId: resultState.threadId,
        finalText,
        stderr: resultState.stderr.trim(),
        usage: resultState.usage,
        errorText: resultState.errorText,
      };
    } finally {
      if (timeoutHandle !== undefined) clearTimeout(timeoutHandle);
      await Promise.all(
        files.cleanupPaths.map((p) =>
          rm(p, { recursive: true, force: true }).catch(() => {})
        ),
      );
    }
  };

  const executeTurn = async (
    payload: HarnessTurnStartPayload,
  ): Promise<void> => {
    const releaseSlot = await acquireSlot();
    const abortState = {
      aborted: false,
      killFn: undefined as (() => void) | undefined,
    };
    activeTurns.set(payload.turnId, {
      abort: () => {
        abortState.aborted = true;
        abortState.killFn?.();
      },
    });

    const mcpHandleRef: {
      current?: { url: string; close: () => Promise<void> };
    } = {};
    try {
      const harness = detectCliHarness(opts.harness);
      if (!harness) {
        await runnerEndpoint.send({
          type: "turn.error",
          turnId: payload.turnId,
          kind: "offline",
          message: `No supported CLI harness found on PATH (checked: ${
            supportedCliHarnesses.join(", ")
          }).`,
        });
        return;
      }
      const resolvedBin = findCliExecutable(harness);
      if (!resolvedBin) {
        await runnerEndpoint.send({
          type: "turn.error",
          turnId: payload.turnId,
          kind: "offline",
          message: `CLI harness "${harness}" binary was not found on PATH.`,
        });
        return;
      }

      const allowLocalTools = payload.allowLocalTools ?? opts.allowLocalTools ??
        false;
      const model = payload.model ?? opts.model;
      const effort = payload.effort ?? opts.effort;

      const sessionCache = await sessionCachePromise;
      const cachedSession = sessionCache.get(payload.conversationKey);
      const canResume = Boolean(
        cachedSession &&
          payload.prefixHash &&
          cachedSession.checkpointHash === payload.prefixHash &&
          cachedSession.harness === harness &&
          (cachedSession.model ?? "") === (model ?? ""),
      );
      const resumeThreadId = canResume ? cachedSession?.threadId : undefined;

      opts.onLog?.(
        `[chaff-harness] turn=${
          payload.turnId.slice(0, 8)
        } conv=${payload.conversationKey} harness=${harness}${
          resumeThreadId ? ` resume=${resumeThreadId.slice(0, 12)}` : " fresh"
        } tools=${payload.tools.length}`,
      );

      const calledDoNothingRef = { value: false };
      const mcpHandle = await startHarnessMcpServer({
        tools: payload.tools,
        onToolCall: async (name, args) => {
          if (name === "do_nothing") {
            calledDoNothingRef.value = true;
          }
          const callId = `mcp_${randomUUID()}`;
          const resultPromise = new Promise<
            { text: string; isError?: boolean }
          >(
            (resolve) => {
              pendingTools.set(callId, { turnId: payload.turnId, resolve });
            },
          );
          await runnerEndpoint.send({
            type: "tool.call",
            turnId: payload.turnId,
            callId,
            name,
            args,
          });
          return await resultPromise;
        },
      });
      mcpHandleRef.current = mcpHandle;

      const firstRun = await runCliOnce({
        harness,
        resolvedBin,
        payload,
        mcpUrl: mcpHandle.url,
        threadId: resumeThreadId,
        allowLocalTools,
        model,
        effort,
        onAbortReady: (killFn) => {
          abortState.killFn = killFn;
          if (abortState.aborted) killFn();
        },
      });

      const firstDetail = firstRun.errorText || firstRun.stderr ||
        `exit code ${firstRun.exitCode}`;
      const firstFailed = firstRun.exitCode !== 0 ||
        Boolean(firstRun.errorText);
      const firstClass = classifyCliFailure(firstDetail);

      const outcome =
        firstFailed && resumeThreadId && firstClass.isMissingThread &&
          !abortState.aborted
          ? await (async () => {
            sessionCache.delete(payload.conversationKey);
            await saveSessionCache(opts.sessionStatePath, sessionCache);
            return await runCliOnce({
              harness,
              resolvedBin,
              payload,
              mcpUrl: mcpHandle.url,
              threadId: undefined,
              allowLocalTools,
              model,
              effort,
              onAbortReady: (killFn) => {
                abortState.killFn = killFn;
                if (abortState.aborted) killFn();
              },
            });
          })()
          : firstRun;

      if (abortState.aborted) {
        await runnerEndpoint.send({
          type: "turn.error",
          turnId: payload.turnId,
          kind: "aborted",
          message: "Turn aborted",
        });
        return;
      }

      if (outcome.exitCode !== 0 || outcome.errorText) {
        const detail = outcome.errorText || outcome.stderr ||
          `${harness} exited with code ${outcome.exitCode}`;
        await runnerEndpoint.send({
          type: "turn.error",
          turnId: payload.turnId,
          kind: classifyCliFailure(detail).kind,
          message: detail,
        });
        return;
      }

      if (outcome.threadId) {
        pendingCommits.set(payload.turnId, {
          threadId: outcome.threadId,
          harness,
          model,
        });
      }

      await runnerEndpoint.send({
        type: "turn.done",
        turnId: payload.turnId,
        text: outcome.finalText,
        ...(calledDoNothingRef.value ? { doNothing: true } : {}),
        ...(outcome.threadId ? { threadId: outcome.threadId } : {}),
        ...(outcome.usage ? { usage: outcome.usage } : {}),
      });
    } catch (error) {
      const message = error instanceof Error ? error.message : String(error);
      await runnerEndpoint
        .send({
          type: "turn.error",
          turnId: payload.turnId,
          kind: "error",
          message,
        })
        .catch(() => {});
    } finally {
      activeTurns.delete(payload.turnId);
      Array.from(pendingTools.entries()).forEach(([callId, pending]) => {
        if (pending.turnId === payload.turnId) {
          pendingTools.delete(callId);
          pending.resolve({ text: "Turn ended", isError: true });
        }
      });
      if (mcpHandleRef.current) {
        await mcpHandleRef.current.close().catch(() => {});
      }
      releaseSlot();
    }
  };

  const enqueueConversationTurn = (payload: HarnessTurnStartPayload): void => {
    const prev = conversationQueues.get(payload.conversationKey) ??
      Promise.resolve();
    const next = prev
      .catch(() => {})
      .then(() => executeTurn(payload))
      .finally(() => {
        if (conversationQueues.get(payload.conversationKey) === next) {
          conversationQueues.delete(payload.conversationKey);
        }
      });
    conversationQueues.set(payload.conversationKey, next);
  };

  const unsubscribe = runnerEndpoint.onMessage(
    async (message: HarnessServerMessage) => {
      if (message.type === "turn.start") {
        enqueueConversationTurn(message.payload);
        return;
      }
      if (message.type === "tool.result") {
        const pending = pendingTools.get(message.callId);
        if (!pending) return;
        pendingTools.delete(message.callId);
        pending.resolve({
          text: message.isError
            ? (message.error ?? message.result ?? "Tool execution failed")
            : (message.result ?? ""),
          ...(message.isError ? { isError: true } : {}),
        });
        return;
      }
      if (message.type === "turn.commit") {
        const pendingCommit = pendingCommits.get(message.turnId);
        if (!pendingCommit) return;
        pendingCommits.delete(message.turnId);
        const sessionCache = await sessionCachePromise;
        sessionCache.set(message.conversationKey, {
          threadId: pendingCommit.threadId,
          checkpointHash: message.checkpointHash,
          harness: pendingCommit.harness,
          ...(pendingCommit.model ? { model: pendingCommit.model } : {}),
        });
        await saveSessionCache(opts.sessionStatePath, sessionCache);
        return;
      }
      if (message.type === "turn.abort") {
        activeTurns.get(message.turnId)?.abort(message.reason);
      }
    },
  );

  return {
    stop: () => {
      unsubscribe();
      activeTurns.forEach((turn) => turn.abort("runner_stopped"));
      activeTurns.clear();
      pendingTools.forEach((p) =>
        p.resolve({ text: "Harness runner stopped", isError: true })
      );
      pendingTools.clear();
    },
  };
};

export const createLocalHarnessEndpoint = (
  opts: HarnessRunnerOptions = {},
): { endpoint: HarnessEndpoint; stop: () => void } => {
  const { agent, runner } = createHarnessPair();
  const { stop } = attachHarnessRunner(runner, opts);
  return { endpoint: agent, stop };
};
