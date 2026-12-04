import type { CheckResult } from "@agentomics/contract";
import { LoaderCircle } from "lucide-react";
import { DatasetSummary } from "./DatasetSummary";
import { type DownloadState, ImageDownload } from "./ImageDownload";

/**
 * The check inside the Docker image: in progress, what's wrong (with the original when this is a prepared copy, or a
 * download when the official image isn't on this computer yet), or a summary.
 */
export function DatasetCheck({ check, onUse, download, onDownload }: {
  check: CheckResult | "checking"; onUse: (folder: string) => void; download: DownloadState; onDownload: (image: string) => void;
}) {
  if (check === "checking") {
    return <p className="dataset-status checking"><LoaderCircle size={14} className="spin" aria-hidden /> Checking the dataset inside the Docker image…</p>;
  }
  if (!check.ok) {
    const downloading = Boolean(check.missingImage && download && !("error" in download));
    return (
      <div className="dataset-problem">
        {!downloading && <p className="dataset-status error">{check.error}</p>}
        {check.suggestion && <button className="mac-secondary" onClick={() => onUse(check.suggestion!)}>Use Original</button>}
        {check.missingImage && <ImageDownload image={check.missingImage} state={download} onDownload={() => onDownload(check.missingImage!)} />}
      </div>
    );
  }
  return <DatasetSummary summary={check.summary} details={check.details ?? {}} />;
}
