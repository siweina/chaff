import { assert, assertEquals, assertRejects } from "@std/assert";
import type { Content, Part } from "@google/genai";
import { pipe } from "gamla";
import { runAgent, z } from "../mod.ts";
import {
  type HistoryEvent,
  injectAccessHistory,
  injectOutputEvent,
  participantUtteranceTurn,
} from "../src/agent.ts";
import { injectDecisionModel } from "../src/decisionModel.ts";
import {
  geminiGenJsonFromConvo,
  injectGeminiGenerateContent,
} from "../src/gemini.ts";
import {
  callGeminiWithFixHistory,
  type GeminiHistoryEvent,
  getOversizedMediaText,
  injectGeminiSdkExchange,
} from "../src/geminiAgent.ts";

const fileSizeLimitApiError = (
  message = "The provided file exceeds the maximum supported size limit.",
) =>
  Object.assign(
    new Error(
      JSON.stringify({
        error: {
          code: 400,
          message,
          status: "INVALID_ARGUMENT",
        },
      }),
    ),
    { status: 400 },
  );

const extractRequestParts = (contents: unknown): Part[] =>
  Array.isArray(contents)
    ? (contents as Content[]).flatMap((c) => c.parts ?? [])
    : [];

Deno.test(
  "callGeminiWithFixHistory recovers from Gemini 400 file size limit exceeded by stripping the oversized attachment with oversized placeholder",
  async () => {
    const oversizedAttachment = {
      kind: "file" as const,
      mimeType: "video/mp4",
      fileUri:
        "https://storage.googleapis.com/example-bucket/attachments/oversized-video.mp4",
      caption: "oversized-video.mp4",
    };

    const events: GeminiHistoryEvent[] = [
      {
        id: "ev-oversized-video",
        type: "participant_utterance",
        isOwn: false,
        name: "user",
        text: "Please summarize this clip",
        attachments: [oversizedAttachment],
        timestamp: 1_000,
      },
    ];

    const attempts = { count: 0 };
    const seenOversizedPlaceholder = { value: false };
    const expectedPlaceholder = getOversizedMediaText([oversizedAttachment])
      .trim();

    const result = await pipe(
      injectGeminiSdkExchange((_signal, { req }) => {
        attempts.count++;
        const parts = extractRequestParts(req.contents);
        const hasMedia = parts.some((p) => Boolean(p.fileData || p.inlineData));
        if (hasMedia) {
          return Promise.reject(fileSizeLimitApiError());
        }
        seenOversizedPlaceholder.value = parts.some(
          (p) =>
            typeof p.text === "string" &&
            p.text.includes(expectedPlaceholder),
        );
        return Promise.resolve({
          parts: [{
            text: "That video is too large to inspect directly.",
          }],
          finishReason: "STOP",
        });
      }),
    )(() => callGeminiWithFixHistory()(events))();

    assertEquals(attempts.count, 2);
    assert(
      seenOversizedPlaceholder.value,
      "Expected oversized media placeholder in retry request",
    );
    assertEquals(
      result.some(
        (p) =>
          p.type === "text" &&
          p.text.includes("too large to inspect directly"),
      ),
      true,
    );
  },
);

Deno.test(
  "callGeminiWithFixHistory preserves newest valid attachment when stripping an older oversized attachment (case-insensitive)",
  async () => {
    const oversizedUri =
      "https://storage.googleapis.com/example-bucket/attachments/too-big.mp4";
    const validUri =
      "https://storage.googleapis.com/example-bucket/attachments/valid.jpg";
    const oversizedAttachment = {
      kind: "file" as const,
      mimeType: "video/mp4",
      fileUri: oversizedUri,
      caption: "too-big.mp4",
    };

    const events: GeminiHistoryEvent[] = [
      {
        id: "ev-old-oversized",
        type: "participant_utterance",
        isOwn: false,
        name: "user",
        text: "Earlier large clip",
        attachments: [oversizedAttachment],
        timestamp: 1_000,
      },
      {
        id: "ev-new-valid",
        type: "participant_utterance",
        isOwn: false,
        name: "user",
        text: "Now check this smaller image",
        attachments: [
          {
            kind: "file",
            mimeType: "image/jpeg",
            fileUri: validUri,
            caption: "valid.jpg",
          },
        ],
        timestamp: 2_000,
      },
    ];

    const seenValid = { value: false };
    const seenOversizedPlaceholder = { value: false };
    const expectedPlaceholder = getOversizedMediaText([oversizedAttachment])
      .trim();

    const result = await pipe(
      injectGeminiSdkExchange((_signal, { req }) => {
        const parts = extractRequestParts(req.contents);
        const uris = parts
          .map((p) => p.fileData?.fileUri)
          .filter((u): u is string => Boolean(u));
        if (uris.includes(oversizedUri)) {
          return Promise.reject(
            fileSizeLimitApiError(
              "The Provided File EXCEEDS The Maximum Supported Size Limit.",
            ),
          );
        }
        seenValid.value = uris.includes(validUri);
        seenOversizedPlaceholder.value = parts.some(
          (p) =>
            typeof p.text === "string" &&
            p.text.includes(expectedPlaceholder),
        );
        return Promise.resolve({
          parts: [{ text: "I can see the smaller image." }],
          finishReason: "STOP",
        });
      }),
    )(() => callGeminiWithFixHistory()(events))();

    assertEquals(
      result.some(
        (p) => p.type === "text" && p.text.includes("see the smaller image"),
      ),
      true,
    );
    assert(
      seenValid.value,
      "Expected newest valid attachment to remain when stripping older oversized attachment",
    );
    assert(
      seenOversizedPlaceholder.value,
      "Expected oversized media placeholder for stripped older attachment",
    );
  },
);

Deno.test(
  "callGeminiWithFixHistory falls back to stripping all attachments when the newest attachment is oversized",
  async () => {
    const validUri =
      "https://storage.googleapis.com/example-bucket/attachments/small.jpg";
    const oversizedUri =
      "https://storage.googleapis.com/example-bucket/attachments/huge.mp4";

    const events: GeminiHistoryEvent[] = [
      {
        id: "ev-old-valid",
        type: "participant_utterance",
        isOwn: false,
        name: "user",
        text: "Earlier image",
        attachments: [
          {
            kind: "file",
            mimeType: "image/jpeg",
            fileUri: validUri,
            caption: "small.jpg",
          },
        ],
        timestamp: 1_000,
      },
      {
        id: "ev-new-oversized",
        type: "participant_utterance",
        isOwn: false,
        name: "user",
        text: "New oversized video",
        attachments: [
          {
            kind: "file",
            mimeType: "video/mp4",
            fileUri: oversizedUri,
            caption: "huge.mp4",
          },
        ],
        timestamp: 2_000,
      },
    ];

    const attempts = { count: 0 };

    const result = await pipe(
      injectGeminiSdkExchange((_signal, { req }) => {
        attempts.count++;
        const parts = extractRequestParts(req.contents);
        const uris = parts
          .map((p) => p.fileData?.fileUri)
          .filter((u): u is string => Boolean(u));
        if (uris.includes(oversizedUri)) {
          return Promise.reject(fileSizeLimitApiError());
        }
        return Promise.resolve({
          parts: [{
            text: "Recovered after stripping oversized newest video.",
          }],
          finishReason: "STOP",
        });
      }),
    )(() => callGeminiWithFixHistory()(events))();

    assertEquals(attempts.count, 3);
    assertEquals(
      result.some(
        (p) =>
          p.type === "text" &&
          p.text.includes("Recovered after stripping oversized newest video"),
      ),
      true,
    );
  },
);

Deno.test(
  "callGeminiWithFixHistory does not loop or swallow file size limit error when history has no attachments",
  async () => {
    const events: GeminiHistoryEvent[] = [
      {
        id: "ev-text-only",
        type: "participant_utterance",
        isOwn: false,
        name: "user",
        text: "Hello",
        timestamp: 1_000,
      },
    ];

    const attempts = { count: 0 };

    await assertRejects(
      () =>
        pipe(
          injectGeminiSdkExchange(() => {
            attempts.count++;
            return Promise.reject(fileSizeLimitApiError());
          }),
        )(() => callGeminiWithFixHistory()(events))(),
      Error,
      "exceeds the maximum supported size limit",
    );

    assertEquals(attempts.count, 1);
  },
);

Deno.test(
  "runAgent recovers on both the oversized-attachment turn and subsequent follow-up turns without poisoning history",
  async () => {
    const oversizedUri =
      "https://storage.googleapis.com/example-bucket/attachments/large-clip.mp4";
    const history: HistoryEvent[] = [
      participantUtteranceTurn({
        name: "user",
        text: "Watch this clip",
        attachments: [
          {
            kind: "file",
            mimeType: "video/mp4",
            fileUri: oversizedUri,
            caption: "large-clip.mp4",
          },
        ],
      }),
    ];

    const runTurn = (replyText: string) =>
      pipe(
        injectDecisionModel(() => Promise.resolve({})),
        injectGeminiSdkExchange((_signal, { req }) => {
          const parts = extractRequestParts(req.contents);
          const uris = parts
            .map((p) => p.fileData?.fileUri)
            .filter((u): u is string => Boolean(u));
          if (uris.includes(oversizedUri)) {
            return Promise.reject(fileSizeLimitApiError());
          }
          return Promise.resolve({
            parts: [{ text: replyText, thoughtSignature: "sig-ok" }],
            finishReason: "STOP",
          });
        }),
        injectAccessHistory(() => Promise.resolve(history)),
        injectOutputEvent((event) => {
          history.push(event);
          return Promise.resolve();
        }),
      )(runAgent)({
        maxIterations: 1,
        tools: [],
        prompt: "Reply briefly.",
        timezoneIANA: "UTC",
      });

    await runTurn("First turn recovered from oversized file.");

    history.push(
      participantUtteranceTurn({
        name: "user",
        text: "Are you still working?",
      }),
    );

    await runTurn("Second turn still works without reset.");

    const utterances = history.filter((e) => e.type === "own_utterance");
    assertEquals(utterances.length, 2);
    assertEquals(
      utterances[0].text,
      "First turn recovered from oversized file.",
    );
    assertEquals(
      utterances[1].text,
      "Second turn still works without reset.",
    );
  },
);

Deno.test(
  "geminiGenJsonFromConvo falls back to attachment-free request on file size limit exceeded",
  async () => {
    const oversizedUri =
      "https://storage.googleapis.com/example-bucket/attachments/large-doc.pdf";
    const attempts = { count: 0 };

    const result = await pipe(
      injectGeminiGenerateContent((req) => {
        attempts.count++;
        const parts = extractRequestParts(req.contents);
        const hasFile = parts.some((p) => Boolean(p.fileData || p.inlineData));
        if (hasFile) {
          return Promise.reject(fileSizeLimitApiError());
        }
        return Promise.resolve(
          {
            candidates: [{ finishReason: "STOP" }],
            text: '{"ok": true}',
          } as unknown as ReturnType<
            Parameters<typeof injectGeminiGenerateContent>[0]
          > extends Promise<infer R> ? R : never,
        );
      }),
    )(() =>
      geminiGenJsonFromConvo(
        { tier: "flash" },
        [{ role: "user", content: "Analyze this file" }],
        z.object({ ok: z.boolean() }),
        [{
          kind: "file",
          mimeType: "application/pdf",
          fileUri: oversizedUri,
          caption: "large-doc.pdf",
        }],
      )
    )();

    assertEquals(attempts.count, 2);
    assertEquals(result, { ok: true });
  },
);
