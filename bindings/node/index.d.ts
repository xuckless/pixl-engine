/** One thing that is not JSON: a file, samples, a graph, a GPU session. */
export type PixlObject = { readonly __pixl: "object" };
/** A compiled audio program no player has taken. */
export type Program = { readonly __pixl: "program" };

export type Objects = Record<string, PixlObject>;

/** What a call made: its report, and objects under the names the next call takes. */
export interface Reply {
  report: any;
  objects: Objects;
}

/** A refusal or a failure, in the engine's own words. */
export class PixlError extends Error {
  constructor(error: { code: string; message: string; detail: Record<string, any> });
  /** The `PixlError` variant: `InvalidRequest`, `Cancelled` and so on. */
  readonly code: string;
  /** The variant with its fields. */
  readonly detail: Record<string, any>;
  /** The request field an `InvalidRequest` names. */
  get field(): string | undefined;
}

export function version(): string | null;
export function callSync(name: string, request?: object, objects?: Objects): Reply;
export function call(
  name: string,
  request?: object,
  objects?: Objects,
  options?: { signal?: AbortSignal },
): Promise<Reply>;

export function object(data: Uint8Array | Float32Array): PixlObject;
export function data(object: PixlObject): Uint8Array | Float32Array | null;
export function cancel(token: PixlObject): boolean;
export function progress(token: PixlObject): { done: number; total: number } | null;

export interface Frame {
  planes: Uint8Array[];
  /** Bytes from one row to the next, at least a row. */
  strides: number[];
}
export function frameSource(
  spec: { width: number; height: number; layout: object; colour: object; duration: object },
  decode: (ticks: number, timescale: number) => Frame,
): PixlObject;

export const EventKind: Readonly<Record<string, number>>;

export interface Event {
  at: number;
  kind: number;
  value: number;
  channel: number;
  key: number;
}

export function takeProgram(object: PixlObject): Program | null;

export class Player {
  constructor(program: Program);
  play(): void;
  stop(): void;
  seek(at: number): void;
  loop(start: number, end: number): boolean;
  clearLoop(): void;
  get position(): number;
  get latency(): number;
  get channels(): number;
  swap(program: Program, fade: number): boolean;
  retired(): Program | null;
  process(output: Float32Array, events?: Event[], input?: Float32Array | null, inputChannels?: number): boolean;
}
