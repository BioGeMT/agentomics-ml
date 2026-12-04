import type { PullProgress } from "@agentomics/contract";
import { Download, LoaderCircle } from "lucide-react";

export type DownloadState = PullProgress | { error: string } | null;

/** Download for an official image the dataset check needs, with layer progress, or why the download failed. */
export function ImageDownload({ image, state, onDownload }: { image: string; state: DownloadState; onDownload: () => void }) {
  if (state && !("error" in state)) {
    return (
      <p className="dataset-status checking">
        <LoaderCircle size={14} className="spin" aria-hidden />
        {state.total ? `Downloading ${image} · ${state.done} of ${state.total} layers` : `Starting the download of ${image}…`}
      </p>
    );
  }
  return (
    <>
      {state && <p className="dataset-status error">{state.error}</p>}
      <button className="mac-secondary" onClick={onDownload}>
        <Download size={13} aria-hidden /> {state ? "Try Again" : "Download Image"}
      </button>
    </>
  );
}
