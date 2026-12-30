import { isRecord } from "./agent.ts";

export const supportedCliHarnesses = [
  "agy",
  "claude",
  "codex",
  "opencode",
] as const;

export type SupportedCliHarness = (typeof supportedCliHarnesses)[number];

export const isSupportedCliHarness = (
  value: string,
): value is SupportedCliHarness =>
  (supportedCliHarnesses as readonly string[]).includes(value);

export type HarnessToolDefinition = {
  name: string;
  description: string;
  inputSchema: Record<string, unknown>;
};

export type HarnessUsage = {
  inputTokens?: number;
  outputTokens?: number;
  cachedTokens?: number;
  thinkingTokens?: number;
  model?: string;
  harness?: string;
};

export type HarnessErrorKind =
  | "quota"
  | "rate_limit"
  | "timeout"
  | "aborted"
  | "offline"
  | "error";

export type HarnessTurnStartPayload = {
  turnId: string;
  conversationKey: string;
  systemPrompt: string;
  conversationContext?: string;
  turnContext?: string;
  timezoneIANA: string;
  fullHistoryText: string;
  deltaHistoryText: string;
  prefixHash: string;
  tools: HarnessToolDefinition[];
  model?: string;
  effort?: string;
  allowLocalTools?: boolean;
};

export type HarnessServerMessage =
  | { type: "turn.start"; payload: HarnessTurnStartPayload }
  | {
    type: "tool.result";
    turnId: string;
    callId: string;
    result?: string;
    error?: string;
    isError?: boolean;
  }
  | {
    type: "turn.commit";
    turnId: string;
    conversationKey: string;
    checkpointHash: string;
  }
  | { type: "turn.abort"; turnId: string; reason?: string };

export type HarnessClientMessage =
  | { type: "stream.chunk"; turnId: string; text: string }
  | { type: "stream.thinking"; turnId: string; text: string }
  | {
    type: "tool.call";
    turnId: string;
    callId: string;
    name: string;
    args: Record<string, unknown>;
  }
  | {
    type: "turn.done";
    turnId: string;
    text: string;
    doNothing?: boolean;
    threadId?: string;
    usage?: HarnessUsage;
  }
  | {
    type: "turn.error";
    turnId: string;
    message: string;
    kind?: HarnessErrorKind;
  };

export type HarnessEndpoint = {
  send: (message: HarnessServerMessage) => Promise<void>;
  onMessage: (
    handler: (message: HarnessClientMessage) => void | Promise<void>,
  ) => () => void;
};

export type HarnessRunnerEndpoint = {
  send: (message: HarnessClientMessage) => Promise<void>;
  onMessage: (
    handler: (message: HarnessServerMessage) => void | Promise<void>,
  ) => () => void;
};

const createChannelSide = <Incoming, Outgoing>(
  deliverToPeer: (message: Outgoing) => Promise<void>,
) => {
  const handlers = new Set<(message: Incoming) => void | Promise<void>>();
  const queued: Incoming[] = [];
  const deliver = async (message: Incoming) => {
    if (handlers.size === 0) {
      queued.push(message);
      return;
    }
    await Promise.all(
      Array.from(handlers).map((handler) => Promise.resolve(handler(message))),
    );
  };
  const onMessage = (handler: (message: Incoming) => void | Promise<void>) => {
    handlers.add(handler);
    if (queued.length > 0) {
      const pending = queued.splice(0);
      pending.forEach((msg) => {
        void Promise.resolve(handler(msg));
      });
    }
    return () => {
      handlers.delete(handler);
    };
  };
  return {
    deliver,
    endpoint: { send: deliverToPeer, onMessage },
  };
};

export const createHarnessPair = (): {
  agent: HarnessEndpoint;
  runner: HarnessRunnerEndpoint;
} => {
  const deliverToRunnerRef: {
    fn: (message: HarnessServerMessage) => Promise<void>;
  } = { fn: () => Promise.resolve() };
  const agentSide = createChannelSide<
    HarnessClientMessage,
    HarnessServerMessage
  >((msg) => deliverToRunnerRef.fn(msg));
  const runnerSide = createChannelSide<
    HarnessServerMessage,
    HarnessClientMessage
  >((msg) => agentSide.deliver(msg));
  deliverToRunnerRef.fn = runnerSide.deliver;
  return {
    agent: agentSide.endpoint,
    runner: runnerSide.endpoint,
  };
};

const fnvOffsetBasis = 0xcbf29ce484222325n;
const fnvPrime = 0x100000001b3n;
const fnvMask = 0xffffffffffffffffn;

export const stableHash = (input: string): string => {
  const bytes = new TextEncoder().encode(input);
  const digest = bytes.reduce(
    (acc, byte) => ((acc ^ BigInt(byte)) * fnvPrime) & fnvMask,
    fnvOffsetBasis,
  );
  return digest.toString(16).padStart(16, "0");
};

const optString = (value: unknown): string | undefined =>
  typeof value === "string" ? value : undefined;

const optNumber = (value: unknown): number | undefined =>
  typeof value === "number" && Number.isFinite(value) ? value : undefined;

const optBoolean = (value: unknown): boolean | undefined =>
  typeof value === "boolean" ? value : undefined;

const parseHarnessErrorKind = (value: unknown): HarnessErrorKind | undefined =>
  value === "quota" ||
    value === "rate_limit" ||
    value === "timeout" ||
    value === "aborted" ||
    value === "offline" ||
    value === "error"
    ? value
    : undefined;

const parseHarnessUsage = (value: unknown): HarnessUsage | undefined => {
  if (!isRecord(value)) return undefined;
  return {
    ...(optNumber(value.inputTokens) !== undefined
      ? { inputTokens: optNumber(value.inputTokens) }
      : {}),
    ...(optNumber(value.outputTokens) !== undefined
      ? { outputTokens: optNumber(value.outputTokens) }
      : {}),
    ...(optNumber(value.cachedTokens) !== undefined
      ? { cachedTokens: optNumber(value.cachedTokens) }
      : {}),
    ...(optNumber(value.thinkingTokens) !== undefined
      ? { thinkingTokens: optNumber(value.thinkingTokens) }
      : {}),
    ...(optString(value.model) !== undefined
      ? { model: optString(value.model) }
      : {}),
    ...(optString(value.harness) !== undefined
      ? { harness: optString(value.harness) }
      : {}),
  };
};

const parseToolDefinition = (value: unknown): HarnessToolDefinition | null => {
  if (!isRecord(value)) return null;
  const name = optString(value.name);
  const description = optString(value.description);
  if (!name || description === undefined || !isRecord(value.inputSchema)) {
    return null;
  }
  return { name, description, inputSchema: value.inputSchema };
};

const parseTurnStartPayload = (
  value: unknown,
): HarnessTurnStartPayload | null => {
  if (!isRecord(value)) return null;
  const turnId = optString(value.turnId);
  const conversationKey = optString(value.conversationKey);
  const systemPrompt = optString(value.systemPrompt);
  const timezoneIANA = optString(value.timezoneIANA);
  const fullHistoryText = optString(value.fullHistoryText);
  const deltaHistoryText = optString(value.deltaHistoryText);
  const prefixHash = optString(value.prefixHash);
  if (
    !turnId ||
    !conversationKey ||
    systemPrompt === undefined ||
    !timezoneIANA ||
    fullHistoryText === undefined ||
    deltaHistoryText === undefined ||
    prefixHash === undefined ||
    !Array.isArray(value.tools)
  ) {
    return null;
  }
  const tools = value.tools
    .map(parseToolDefinition)
    .filter((t): t is HarnessToolDefinition => t !== null);
  return {
    turnId,
    conversationKey,
    systemPrompt,
    ...(optString(value.conversationContext) !== undefined
      ? { conversationContext: optString(value.conversationContext) }
      : {}),
    ...(optString(value.turnContext) !== undefined
      ? { turnContext: optString(value.turnContext) }
      : {}),
    timezoneIANA,
    fullHistoryText,
    deltaHistoryText,
    prefixHash,
    tools,
    ...(optString(value.model) !== undefined
      ? { model: optString(value.model) }
      : {}),
    ...(optString(value.effort) !== undefined
      ? { effort: optString(value.effort) }
      : {}),
    ...(optBoolean(value.allowLocalTools) !== undefined
      ? { allowLocalTools: optBoolean(value.allowLocalTools) }
      : {}),
  };
};

export const parseHarnessServerMessage = (
  value: unknown,
): HarnessServerMessage | null => {
  if (!isRecord(value)) return null;
  if (value.type === "turn.start") {
    const payload = parseTurnStartPayload(value.payload);
    return payload ? { type: "turn.start", payload } : null;
  }
  if (value.type === "tool.result") {
    const turnId = optString(value.turnId);
    const callId = optString(value.callId);
    if (!turnId || !callId) return null;
    return {
      type: "tool.result",
      turnId,
      callId,
      ...(optString(value.result) !== undefined
        ? { result: optString(value.result) }
        : {}),
      ...(optString(value.error) !== undefined
        ? { error: optString(value.error) }
        : {}),
      ...(optBoolean(value.isError) !== undefined
        ? { isError: optBoolean(value.isError) }
        : {}),
    };
  }
  if (value.type === "turn.commit") {
    const turnId = optString(value.turnId);
    const conversationKey = optString(value.conversationKey);
    const checkpointHash = optString(value.checkpointHash);
    if (!turnId || !conversationKey || !checkpointHash) return null;
    return { type: "turn.commit", turnId, conversationKey, checkpointHash };
  }
  if (value.type === "turn.abort") {
    const turnId = optString(value.turnId);
    if (!turnId) return null;
    return {
      type: "turn.abort",
      turnId,
      ...(optString(value.reason) !== undefined
        ? { reason: optString(value.reason) }
        : {}),
    };
  }
  return null;
};

export const parseHarnessClientMessage = (
  value: unknown,
): HarnessClientMessage | null => {
  if (!isRecord(value)) return null;
  const turnId = optString(value.turnId);
  if (!turnId) return null;
  if (value.type === "stream.chunk") {
    const text = optString(value.text);
    return text !== undefined ? { type: "stream.chunk", turnId, text } : null;
  }
  if (value.type === "stream.thinking") {
    const text = optString(value.text);
    return text !== undefined
      ? { type: "stream.thinking", turnId, text }
      : null;
  }
  if (value.type === "tool.call") {
    const callId = optString(value.callId);
    const name = optString(value.name);
    if (!callId || !name) return null;
    const args = isRecord(value.args) ? value.args : {};
    return { type: "tool.call", turnId, callId, name, args };
  }
  if (value.type === "turn.done") {
    const text = optString(value.text);
    if (text === undefined) return null;
    const usage = parseHarnessUsage(value.usage);
    return {
      type: "turn.done",
      turnId,
      text,
      ...(optBoolean(value.doNothing) !== undefined
        ? { doNothing: optBoolean(value.doNothing) }
        : {}),
      ...(optString(value.threadId) !== undefined
        ? { threadId: optString(value.threadId) }
        : {}),
      ...(usage ? { usage } : {}),
    };
  }
  if (value.type === "turn.error") {
    const message = optString(value.message);
    if (message === undefined) return null;
    const kind = parseHarnessErrorKind(value.kind);
    return {
      type: "turn.error",
      turnId,
      message,
      ...(kind ? { kind } : {}),
    };
  }
  return null;
};
