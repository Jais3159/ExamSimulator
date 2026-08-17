import { useState, useEffect } from 'react';
import { getHealth } from '../services/api';

/**
 * StatusIndicator — shows backend connectivity & system info.
 */
export default function StatusIndicator() {
  const [health, setHealth] = useState(null);
  const [error, setError] = useState(null);
  const [loading, setLoading] = useState(true);

  const fetchHealth = async () => {
    setLoading(true);
    setError(null);
    try {
      const data = await getHealth();
      setHealth(data);
    } catch (err) {
      setError(err.message);
      setHealth(null);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    fetchHealth();
  }, []);

  if (loading) {
    return (
      <div className="flex items-center gap-2 text-surface-200">
        <span className="inline-block h-2.5 w-2.5 rounded-full bg-surface-700 animate-pulse" />
        <span className="text-sm">Connecting…</span>
      </div>
    );
  }

  if (error) {
    return (
      <div className="rounded-xl border border-danger/30 bg-danger/5 p-5">
        <div className="flex items-center gap-2 mb-3">
          <span className="inline-block h-2.5 w-2.5 rounded-full bg-danger animate-pulse" />
          <span className="font-medium text-danger">Backend Offline</span>
        </div>
        <p className="text-sm text-surface-200 mb-4 font-mono">{error}</p>
        <button
          onClick={fetchHealth}
          className="rounded-lg bg-danger/20 px-4 py-2 text-sm font-medium text-danger hover:bg-danger/30 transition-colors cursor-pointer"
        >
          Retry Connection
        </button>
      </div>
    );
  }

  return (
    <div className="rounded-xl border border-primary-500/20 bg-primary-500/5 p-5">
      <div className="flex items-center gap-2 mb-4">
        <span className="inline-block h-2.5 w-2.5 rounded-full bg-success shadow-[0_0_8px_rgba(16,185,129,0.6)]" />
        <span className="font-medium text-success">System Online</span>
      </div>

      <div className="grid grid-cols-2 gap-3 text-sm">
        <InfoRow label="Application" value={health.app} />
        <InfoRow label="Version" value={health.version} />
        <InfoRow label="Database" value={health.database} />
        <InfoRow label="Status" value={health.status} />
        <div className="col-span-2">
          <InfoRow label="LM Studio" value={health.lm_studio_url} mono />
        </div>
      </div>

      <button
        onClick={fetchHealth}
        className="mt-4 rounded-lg bg-primary-500/10 px-4 py-2 text-sm font-medium text-primary-400 hover:bg-primary-500/20 transition-colors cursor-pointer"
      >
        Refresh
      </button>
    </div>
  );
}

function InfoRow({ label, value, mono = false }) {
  return (
    <div>
      <span className="text-surface-200/60 text-xs uppercase tracking-wider">{label}</span>
      <p className={`text-surface-100 mt-0.5 ${mono ? 'font-mono text-xs' : ''}`}>
        {value}
      </p>
    </div>
  );
}
