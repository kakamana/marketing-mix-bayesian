"use client";

import { useState } from "react";

const API = process.env.NEXT_PUBLIC_API ?? "http://localhost:8000";

const CHANNELS = ["tv", "digital", "radio", "print", "ooh"] as const;
type Channel = (typeof CHANNELS)[number];

type ChannelStat = {
  spend: number;
  contribution: number;
  share_pct: number;
  roas: number;
};

type AttributeOut = {
  channel_contribution: Record<string, ChannelStat>;
  total_predicted_contribution: number;
  recommended_reallocation: Record<string, number>;
  expected_lift_pct: number;
  extrapolation_warning: string[];
  track: string;
  disclaimer: string;
};

const DEFAULT_PLAN: Record<Channel, number> = {
  tv: 700,
  digital: 600,
  radio: 250,
  print: 180,
  ooh: 320,
};

export default function Home() {
  const [plan, setPlan] = useState<Record<Channel, number>>(DEFAULT_PLAN);
  const [out, setOut] = useState<AttributeOut | null>(null);
  const [loading, setLoading] = useState(false);

  function set(ch: Channel, value: number) {
    setPlan((p) => ({ ...p, [ch]: value }));
  }

  async function run() {
    setLoading(true);
    const res = await fetch(`${API}/attribute`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(plan),
    });
    setOut(await res.json());
    setLoading(false);
  }

  const total = CHANNELS.reduce((s, ch) => s + plan[ch], 0);

  return (
    <main className="min-h-screen p-8 max-w-5xl mx-auto">
      <h1 className="text-3xl font-bold">Marketing Mix Allocator</h1>
      <p className="opacity-70 mb-6">
        Move the sliders, see the contribution waterfall, ROAS leaderboard, and
        the recommended reallocation that holds total spend constant.
      </p>

      <section className="grid grid-cols-1 md:grid-cols-2 gap-6">
        <div className="rounded-2xl border p-5">
          <h2 className="text-lg font-semibold mb-4">Weekly spend plan (per market)</h2>
          {CHANNELS.map((ch) => (
            <Slider
              key={ch}
              label={`${ch.toUpperCase()}: ${plan[ch].toFixed(0)}`}
              value={plan[ch]}
              min={0}
              max={2500}
              step={10}
              onChange={(v) => set(ch, v)}
            />
          ))}
          <div className="mt-2 text-sm opacity-70">Total: {total.toFixed(0)}</div>
          <button
            onClick={run}
            disabled={loading}
            className="mt-4 rounded-xl px-4 py-2 bg-black text-white disabled:opacity-50"
          >
            {loading ? "Attributing..." : "Run attribution"}
          </button>
        </div>

        <div className="rounded-2xl border p-5">
          <h2 className="text-lg font-semibold mb-4">Outcome</h2>
          {!out && (
            <p className="text-sm opacity-60">
              Run the attribution to see channel contribution, ROAS, and a
              recommended reallocation.
            </p>
          )}
          {out && (
            <>
              <div className="text-xs uppercase opacity-60">
                Track: {out.track} · Total predicted contribution:{" "}
                {out.total_predicted_contribution.toFixed(2)}
              </div>

              <div className="mt-4">
                <div className="text-xs uppercase opacity-60 mb-1">
                  Contribution waterfall
                </div>
                {CHANNELS.map((ch) => {
                  const c = out.channel_contribution[ch];
                  if (!c) return null;
                  return (
                    <Bar
                      key={ch}
                      label={`${ch.toUpperCase()} (${c.share_pct.toFixed(1)}%)`}
                      value={c.share_pct}
                    />
                  );
                })}
              </div>

              <div className="mt-4">
                <div className="text-xs uppercase opacity-60 mb-1">ROAS leaderboard</div>
                <ul className="text-sm">
                  {[...CHANNELS]
                    .sort(
                      (a, b) =>
                        (out.channel_contribution[b]?.roas ?? 0) -
                        (out.channel_contribution[a]?.roas ?? 0),
                    )
                    .map((ch) => (
                      <li key={ch} className="flex justify-between border-b py-1">
                        <span>{ch.toUpperCase()}</span>
                        <span className="font-mono">
                          {(out.channel_contribution[ch]?.roas ?? 0).toFixed(5)}
                        </span>
                      </li>
                    ))}
                </ul>
              </div>

              <div className="mt-4">
                <div className="text-xs uppercase opacity-60 mb-1">
                  Recommended reallocation (lift {out.expected_lift_pct.toFixed(1)}%)
                </div>
                <ul className="text-sm">
                  {CHANNELS.map((ch) => {
                    const cur = plan[ch];
                    const rec = out.recommended_reallocation[ch] ?? cur;
                    const delta = rec - cur;
                    return (
                      <li key={ch} className="flex justify-between border-b py-1">
                        <span>{ch.toUpperCase()}</span>
                        <span className="font-mono">
                          {cur.toFixed(0)} → {rec.toFixed(0)}{" "}
                          <span className={delta >= 0 ? "text-green-700" : "text-red-700"}>
                            ({delta >= 0 ? "+" : ""}
                            {delta.toFixed(0)})
                          </span>
                        </span>
                      </li>
                    );
                  })}
                </ul>
                {out.extrapolation_warning.length > 0 && (
                  <p className="mt-2 text-xs text-amber-700">
                    Extrapolation warning: {out.extrapolation_warning.join(", ")}
                  </p>
                )}
              </div>

              <p className="mt-4 text-xs opacity-60 italic">{out.disclaimer}</p>
            </>
          )}
        </div>
      </section>
    </main>
  );
}

function Slider({
  label,
  value,
  min,
  max,
  step,
  onChange,
}: {
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  onChange: (v: number) => void;
}) {
  return (
    <div className="mb-3">
      <div className="text-sm mb-1">{label}</div>
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(e) => onChange(Number(e.target.value))}
        className="w-full"
      />
    </div>
  );
}

function Bar({ label, value }: { label: string; value: number }) {
  const pct = Math.max(0, Math.min(value, 100));
  return (
    <div className="mb-2">
      <div className="text-xs flex justify-between mb-1">
        <span>{label}</span>
        <span>{value.toFixed(1)}%</span>
      </div>
      <div className="w-full h-2 bg-gray-200 rounded-full">
        <div
          className="h-2 bg-blue-600 rounded-full"
          style={{ width: `${pct}%` }}
        />
      </div>
    </div>
  );
}
