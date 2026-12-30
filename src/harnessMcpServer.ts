import { Buffer } from "node:buffer";
import { randomBytes } from "node:crypto";
import {
  createServer,
  type IncomingMessage,
  type ServerResponse,
} from "node:http";
import { isRecord } from "./agent.ts";
import type { HarnessToolDefinition } from "./harnessProtocol.ts";

export type HarnessMcpToolCallHandler = (
  name: string,
  args: Record<string, unknown>,
) => Promise<{ text: string; isError?: boolean }>;

export type HarnessMcpServerHandle = {
  url: string;
  close: () => Promise<void>;
};

const readRequestBody = (req: IncomingMessage): Promise<string> =>
  new Promise((resolve, reject) => {
    const chunks: Uint8Array[] = [];
    req.on("data", (chunk: Uint8Array | string) => {
      chunks.push(
        typeof chunk === "string" ? Buffer.from(chunk, "utf8") : chunk,
      );
    });
    req.on("end", () => {
      resolve(Buffer.concat(chunks).toString("utf8"));
    });
    req.on("error", reject);
  });

const sendJson = (
  res: ServerResponse,
  status: number,
  payload: unknown,
): void => {
  const body = JSON.stringify(payload);
  res.writeHead(status, {
    "content-type": "application/json",
    "content-length": String(Buffer.byteLength(body, "utf8")),
  });
  res.end(body);
};

const jsonRpcSuccess = (id: unknown, result: unknown) => ({
  jsonrpc: "2.0",
  id,
  result,
});

const jsonRpcError = (id: unknown, code: number, message: string) => ({
  jsonrpc: "2.0",
  id,
  error: { code, message },
});

const handleJsonRpcItem = async (
  raw: unknown,
  tools: HarnessToolDefinition[],
  onToolCall: HarnessMcpToolCallHandler,
): Promise<Record<string, unknown> | null> => {
  if (!isRecord(raw) || typeof raw.method !== "string") {
    return jsonRpcError(null, -32600, "Invalid JSON-RPC request");
  }
  const hasId = "id" in raw && raw.id !== undefined;
  const id = hasId ? raw.id : null;
  const method = raw.method;
  const params = isRecord(raw.params) ? raw.params : {};

  if (!hasId || method.startsWith("notifications/")) {
    return null;
  }

  if (method === "initialize") {
    const clientVersion = typeof params.protocolVersion === "string"
      ? params.protocolVersion
      : "2025-03-26";
    return jsonRpcSuccess(id, {
      protocolVersion: clientVersion,
      capabilities: { tools: {} },
      serverInfo: { name: "chaff-harness", version: "0.1.0" },
    });
  }

  if (method === "ping" || method === "server/discover") {
    return jsonRpcSuccess(id, {});
  }

  if (method === "tools/list") {
    return jsonRpcSuccess(id, {
      tools: tools.map((t) => ({
        name: t.name,
        description: t.description,
        inputSchema: t.inputSchema,
      })),
    });
  }

  if (method === "tools/call") {
    const toolName = typeof params.name === "string" ? params.name : "";
    if (!toolName) {
      return jsonRpcError(id, -32602, "Missing tool name");
    }
    const rawArgs = isRecord(params.arguments) ? params.arguments : {};
    try {
      const outcome = await onToolCall(toolName, rawArgs);
      return jsonRpcSuccess(id, {
        content: [{ type: "text", text: outcome.text }],
        ...(outcome.isError ? { isError: true } : {}),
      });
    } catch (error) {
      const message = error instanceof Error ? error.message : String(error);
      return jsonRpcSuccess(id, {
        content: [{ type: "text", text: `Tool error: ${message}` }],
        isError: true,
      });
    }
  }

  return jsonRpcSuccess(id, {});
};

export const startHarnessMcpServer = async ({
  tools,
  onToolCall,
}: {
  tools: HarnessToolDefinition[];
  onToolCall: HarnessMcpToolCallHandler;
}): Promise<HarnessMcpServerHandle> => {
  const secretToken = randomBytes(16).toString("hex");
  const expectedPath = `/mcp/${secretToken}`;

  const server = createServer((req, res) => {
    const reqUrl = new URL(req.url ?? "/", "http://127.0.0.1");
    if (reqUrl.pathname !== expectedPath) {
      res.writeHead(404);
      res.end("Not found");
      return;
    }
    if (req.method === "DELETE") {
      res.writeHead(200);
      res.end();
      return;
    }
    if (req.method !== "POST") {
      res.writeHead(405, { allow: "POST, DELETE" });
      res.end("Method not allowed");
      return;
    }

    void readRequestBody(req)
      .then(async (rawText) => {
        const parsed: unknown = JSON.parse(rawText);
        if (Array.isArray(parsed)) {
          const results = (
            await Promise.all(
              parsed.map((item) => handleJsonRpcItem(item, tools, onToolCall)),
            )
          ).filter((r): r is Record<string, unknown> => r !== null);
          if (results.length === 0) {
            res.writeHead(202);
            res.end();
            return;
          }
          sendJson(res, 200, results);
          return;
        }
        const single = await handleJsonRpcItem(parsed, tools, onToolCall);
        if (single === null) {
          res.writeHead(202);
          res.end();
          return;
        }
        sendJson(res, 200, single);
      })
      .catch((error) => {
        const message = error instanceof Error ? error.message : String(error);
        sendJson(res, 400, jsonRpcError(null, -32700, message));
      });
  });

  await new Promise<void>((resolve, reject) => {
    server.once("error", reject);
    server.listen(0, "127.0.0.1", () => {
      server.removeListener("error", reject);
      resolve();
    });
  });

  const addr = server.address();
  if (!addr || typeof addr === "string") {
    await new Promise<void>((resolve) => server.close(() => resolve()));
    throw new Error("Failed to bind ephemeral localhost port for MCP server");
  }
  const url = `http://127.0.0.1:${addr.port}${expectedPath}`;

  const close = (): Promise<void> =>
    new Promise((resolve) => {
      server.close(() => resolve());
      server.closeAllConnections?.();
    });

  return { url, close };
};
