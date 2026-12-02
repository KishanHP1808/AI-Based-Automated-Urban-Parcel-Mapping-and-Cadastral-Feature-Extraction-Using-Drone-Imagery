import React, { useEffect, useState } from "react";
import { BrainCircuit } from "lucide-react";
import { PageHeader } from "../components/CommandPrimitives";
import { api } from "../services/api";

export const Training: React.FC = () => {
  const [models, setModels] = useState<any[]>([]);
  const [versionName, setVersionName] = useState("rf_urban_ward_v1");
  const [nEstimators, setNEstimators] = useState(180);
  const [samplesJson, setSamplesJson] = useState("");
  const [trainOut, setTrainOut] = useState<any>(null);
  const [err, setErr] = useState<string | null>(null);

  const loadModels = async () => {
    try {
      setModels(await api.listModels());
    } catch (ex: any) {
      setErr(ex?.message || "Could not load registered classifier models.");
    }
  };

  useEffect(() => {
    loadModels();
  }, []);

  const handleLoadSampleTemplate = () => {
    // 24 labeled 26-feature prototype rows strictly for demonstrating JSON training input format
    const rows = [];
    for (let i = 0; i < 12; i++) {
      rows.push({
        label: "building",
        features: [0.62, 0.58, 0.55, 0.08, 0.08, 0.08, -0.02, -0.03, 0.16, 0.62, 1.2, 0.72, 0.35, 0.65, 6.2, 2.1, 0.14, 130 + i * 3, 48, 0.9, 0.88, 1.4, 0.72, 5.5, 7.0, 0.9],
      });
      rows.push({
        label: "tree_canopy",
        features: [0.19, 0.39, 0.17, 0.09, 0.11, 0.07, 0.42, 0.38, 0.58, 0.39, 2.4, 0.52, 0.22, 0.42, 7.2, 2.5, 0.24, 52 + i * 2, 32, 0.7, 0.58, 1.3, 0.56, 4.5, 7.5, 1.6],
      });
    }
    setSamplesJson(JSON.stringify(rows, null, 2));
  };

  const handleTrain = async () => {
    setErr(null);
    try {
      const parsed = JSON.parse(samplesJson);
      const res = await api.trainRandomForest({
        version_name: versionName,
        n_estimators: nEstimators,
        samples: parsed,
        seed: 42,
      });
      setTrainOut(res);
      await loadModels();
    } catch (e: any) {
      setErr(e.message);
    }
  };

  return (
    <div className="space-y-6">
      <PageHeader
        eyebrow="Classifier Model Lifecycle"
        title="Random Forest Training &amp; Model Versioning"
        subtitle="Optional training panel (train/val/test split, confusion matrix, versioning). System operates out-of-the-box with baseline RF + SAM/fallback."
      />

      <div className="geo-panel rounded-2xl p-5 space-y-3.5 text-xs">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2 font-semibold text-[#F3EFE6] text-sm">
            <BrainCircuit className="h-4 w-4 text-[#C49BFF]" /> Train Versioned Random Forest Classifier
          </div>
          <button
            onClick={handleLoadSampleTemplate}
            className="geo-btn-secondary rounded-lg px-3 py-1.5 text-xs"
          >
            Load 26-Feature JSON Template
          </button>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
          <label className="space-y-1">
            <span className="text-[#C9C1B1]">Model Version Tag</span>
            <input
              value={versionName}
              onChange={(e) => setVersionName(e.target.value)}
              className="geo-input w-full rounded-lg px-2.5 py-2 font-mono"
            />
          </label>
          <label className="space-y-1">
            <span className="text-[#C9C1B1]">Trees (n_estimators)</span>
            <input
              type="number"
              value={nEstimators}
              onChange={(e) => setNEstimators(Number(e.target.value))}
              className="geo-input w-full rounded-lg px-2.5 py-2"
            />
          </label>
        </div>

        <textarea
          rows={6}
          placeholder='[{"label": "building", "features": [...26 values...]}, ...]'
          value={samplesJson}
          onChange={(e) => setSamplesJson(e.target.value)}
          className="geo-input w-full rounded-lg p-2.5 font-mono text-[11px]"
        />

        <button
          onClick={handleTrain}
          className="geo-btn-primary rounded-lg px-4 py-2 font-semibold"
        >
          Train &amp; Register RF Model
        </button>
        {err && <div className="text-red-300">{err}</div>}

        {trainOut && (
          <div className="geo-panel-beige rounded-xl p-3.5 space-y-1.5">
            <div className="font-semibold text-[#5C1EC2]">
              Trained {trainOut.version} — Test Accuracy: {trainOut.test_accuracy} | Macro F1: {trainOut.test_macro_f1}
            </div>
            <div className="text-[#182922]">
              Split: Train={trainOut.train_samples}, Val={trainOut.val_samples}, Test={trainOut.test_samples}
            </div>
            <div className="font-mono text-[11px] text-[#263F36] overflow-x-auto">
              Labels: {JSON.stringify(trainOut.labels)} | Confusion Matrix: {JSON.stringify(trainOut.confusion_matrix)}
            </div>
          </div>
        )}
      </div>

      <div className="geo-panel rounded-2xl p-5 space-y-3">
        <div className="text-sm font-semibold text-[#F3EFE6]">Registered Model Versions ({models.length})</div>
        {models.length === 0 ? (
          <div className="text-xs text-[#C9C1B1]">No custom RF models trained yet (using bootstrap_physical_rf_v1).</div>
        ) : (
          <div className="space-y-2 text-xs">
            {models.map((m) => (
              <div key={m.id} className="geo-inset rounded-xl p-3 flex flex-wrap justify-between gap-2">
                <div>
                  <div className="font-semibold text-[#F3EFE6]">{m.name}</div>
                  <div className="text-[#C9C1B1]">
                    Test Acc: {m.metrics?.test_accuracy} • Macro F1: {m.metrics?.test_macro_f1}
                  </div>
                </div>
                <span className="font-mono text-[#C49BFF]">{m.version_tag}</span>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
};
