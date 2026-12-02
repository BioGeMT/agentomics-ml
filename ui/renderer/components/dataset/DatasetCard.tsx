import type { CheckResult } from "@agentomics/contract";
import { DatasetCheck } from "./DatasetCheck";
import { DatasetHeader } from "./DatasetHeader";
import { DatasetPrompt } from "./DatasetPrompt";
import type { DownloadState } from "./ImageDownload";

/** The chosen dataset folder and the result of checking it; before one is chosen, what to bring. */
export function DatasetCard({ folder, check, download, onChoose, onExample, onUse, onReveal, onDownload }: {
  folder: string | null; check: CheckResult | "checking" | null; download: DownloadState;
  onChoose: () => void; onExample: () => void; onUse: (folder: string) => void; onReveal: (folder: string) => void; onDownload: (image: string) => void;
}) {
  if (!folder) return <DatasetPrompt onChoose={onChoose} onExample={onExample} />;
  const title = (check && check !== "checking" && check.ok && check.details?.title) || folder.split("/").pop()!;
  return (
    <section className="dataset-card">
      <DatasetHeader folder={folder} title={title} onChoose={onChoose} onReveal={() => onReveal(folder)} />
      {check && <DatasetCheck check={check} onUse={onUse} download={download} onDownload={onDownload} />}
    </section>
  );
}
