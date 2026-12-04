// What the desktop app and the UI agree on: the calls the page can make (window.agentomics), the
// events the app sends it, and the data both pass. Types only, so nothing here ends up in a bundle;
// import it with `import type`. The runtime parts are small pure functions: ./protocol.ts, the
// agentomics:// protocol (how the page reads runs); ./events.ts, the schema of Agentomics' own event;
// and ./snapshot.ts, how a finished iteration's files read.

export type Provider = "Codex" | "OpenRouter";
export type Model = { id: string; label: string };

export type Accounts = {
  codex: { signedIn: boolean };
  openrouter: { configured: boolean; source: "app" | "environment" | null; masked: string | null };
};

export type ImageOption = { name: string; tag?: string; updated?: string; size?: number | string; created?: string; downloaded?: boolean; live?: boolean };
export type ImageList = { selected: string; dockerError: string | null; hubError: string | null; official: ImageOption[]; local: ImageOption[] };
export type PullProgress = { name: string; done: number; total: number; status: string };

export type DatasetDetails = { title?: string; classes?: Record<string, number>; features?: number };
export type CheckResult =
  | { ok: true; summary: Record<string, any>; details?: DatasetDetails }
  | { ok: false; error: string; suggestion?: string; /** An official image that isn't downloaded yet: the app offers to download it. */ missingImage?: string };

export type StartRunOptions = {
  folder: string;
  image?: string;
  provider?: Provider;
  model: string;
  iterations: number;
  timeoutMinutes: number;
  valMetric?: string;
  userPrompt?: string;
  /**
   * Fork an ended run: keep its first `iterations` iterations and run more on top (agentomics-run --fork-from-run).
   * change: what the new iterations should do differently, added to the run's goal.
   */
  forkFrom?: { workspace: string; iterations: number; change?: string };
};

export type RunStatus = "running" | "finished" | "failed" | "interrupted";

/** The lobby's figures for a run: its main metric at its best validation score, the test score, iterations done. */
export type RunSummary = { metric: string | null; best: number | null; test: number | null; done: number; total: number | null; history: (number | null)[] };

export type RunEntry = {
  id: string;
  dataset: string;
  folder: string;
  image: string;
  provider?: Provider;
  model: string;
  iterations: number;
  /** The run's time limit (agentomics-run --timeout). */
  timeoutMinutes?: number;
  /** The agentomics-run process, which leads its own process group. */
  pid?: number;
  workspace: string;
  status: RunStatus;
  startedAt: number;
  endedAt?: number;
  exitCode?: number | null;
  /** Set when the run was stopped from the app. */
  stopped?: boolean;
  /** Why agentomics-run couldn't be started (e.g. EACCES), when it never ran. */
  startError?: string;
  /** The run this one was forked from, and how many of its iterations it kept. */
  forkedFrom?: { id: string; iterations: number };
  /** Set by listRuns. */
  summary?: RunSummary;
};

/** The end of agentomics-run's output so far (its warnings and errors included), and the file it goes to. */
export type RunnerLog = { log: string; logFile: string };

/** How a run's agentomics-run ended, for when its event log can't say: before the run recorded anything. */
export type RunnerOutcome = {
  exitCode: number | null;
  /** Stopped from the app. */
  stopped?: boolean;
  startError?: string;
  /** The end of the runner's output. */
  log: string;
  logFile: string;
};

export type Result = { ok: true } | { ok: false; error: string };
export type DeleteRunResult = { ok: true } | { ok: false; cancelled?: boolean; error?: string };
export type SaveKeyResult = { ok: true; masked: string | null } | { ok: false; error: string };
/** Whether Docker is installed, and whether its engine answers. */
export type DockerStatus = { installed: boolean; running: boolean; version?: string };

/** Light or dark: following the Mac (the default), or pinned to one. */
export type Appearance = "system" | "light" | "dark";

export type MenuAction = "new-run" | "settings" | "toggle-contents" | "toggle-figures";
/** Which of the run page's sidebars are showing, for the View menu's Show/Hide items; null where there are none. */
export type ViewState = { contents: boolean; figures: boolean } | null;
export type RunMenuAction = "open" | "fork" | "show" | "stop" | "trash";

/** ipcRenderer.invoke channels: the arguments each takes and what it resolves with. */
export type InvokeChannels = {
  "pick-folder": { args: []; result: string | null };
  "example-dataset": { args: []; result: string };
  "list-images": { args: []; result: ImageList };
  "set-image": { args: [name: string]; result: string };
  "check-live-view": { args: [name: string]; result: boolean | null };
  "pull-image": { args: [name: string]; result: Result };
  "get-accounts": { args: []; result: Accounts };
  "codex-sign-in": { args: []; result: Result };
  "save-openrouter-key": { args: [key: string]; result: SaveKeyResult };
  "remove-openrouter-key": { args: []; result: boolean };
  "list-models": { args: [provider: Provider]; result: Model[] };
  "check-dataset": { args: [folder: string, image?: string]; result: CheckResult };
  "start-run": { args: [options: StartRunOptions]; result: RunEntry };
  "list-runs": { args: []; result: RunEntry[] };
  "stop-run": { args: [id: string]; result: boolean };
  "stop-run-in": { args: [workspace: string]; result: boolean };
  "runner-outcome": { args: [workspace: string]; result: RunnerOutcome | null };
  "runner-log": { args: [workspace: string]; result: RunnerLog | null };
  "show-file": { args: [file: string]; result: void };
  "delete-run": { args: [id: string]; result: DeleteRunResult };
  "run-menu": { args: [id: string]; result: RunMenuAction | null };
  "show-folder": { args: [folder: string]; result: void };
  "set-view-state": { args: [state: ViewState]; result: void };
  "get-appearance": { args: []; result: Appearance };
  "docker-status": { args: []; result: DockerStatus };
  "open-docker": { args: []; result: boolean };
  "set-appearance": { args: [appearance: Appearance]; result: Appearance };
};

/** webContents.send events from the app to the page. */
export type EventChannels = {
  menu: MenuAction;
  "pull-progress": PullProgress;
};

/** window.agentomics, exposed by the desktop app's preload. Absent in a plain browser. */
export type DesktopApi = {
  pickFolder(): Promise<string | null>;
  /** The folder of the example dataset the app carries, ready to run on. */
  exampleDataset(): Promise<string>;
  listImages(): Promise<ImageList>;
  setImage(name: string): Promise<string>;
  checkLiveView(name: string): Promise<boolean | null>;
  pullImage(name: string): Promise<Result>;
  /** Returns a function that stops listening. */
  onPullProgress(callback: (progress: PullProgress) => void): () => void;
  listModels(provider: Provider): Promise<Model[]>;
  getAccounts(): Promise<Accounts>;
  codexSignIn(): Promise<Result>;
  saveOpenRouterKey(key: string): Promise<SaveKeyResult>;
  removeOpenRouterKey(): Promise<boolean>;
  /** The real path of a file or folder dropped on the window. */
  pathForFile(file: File): string;
  checkDataset(folder: string, image?: string): Promise<CheckResult>;
  startRun(options: StartRunOptions): Promise<RunEntry>;
  listRuns(): Promise<RunEntry[]>;
  stopRun(id: string): Promise<boolean>;
  /** Asks, then stops the run in this workspace. False when cancelled, or when the app isn't running it. */
  stopRunIn(workspace: string): Promise<boolean>;
  /** How the run in this workspace ended, from the app's history and the runner's output; null if unknown. */
  runnerOutcome(workspace: string): Promise<RunnerOutcome | null>;
  /** agentomics-run's output so far, for a run this app started (running or not); null for any other run. */
  runnerLog(workspace: string): Promise<RunnerLog | null>;
  /** Shows a run's file in Finder or Explorer. */
  showFile(file: string): Promise<void>;
  /** Menu commands (New Run, Settings…, the View menu's sidebars). Returns a function that stops listening. */
  onMenu(callback: (action: MenuAction) => void): () => void;
  deleteRun(id: string): Promise<DeleteRunResult>;
  runMenu(id: string): Promise<RunMenuAction | null>;
  showFolder(folder: string): Promise<void>;
  /** Tells the View menu which sidebars are showing (null: this page has none). */
  setViewState(state: ViewState): Promise<void>;
  getAppearance(): Promise<Appearance>;
  dockerStatus(): Promise<DockerStatus>;
  /** Starts Docker Desktop. */
  openDocker(): Promise<boolean>;
  setAppearance(appearance: Appearance): Promise<Appearance>;
};

declare global {
  interface Window {
    agentomics?: DesktopApi;
  }
}
