import { useAgentStore } from '../store/agentStore'

export default function LiveView() {
  const snapshot = useAgentStore((s) => s.snapshot)
  const frame = snapshot?.frame

  return (
    <section className="rounded-lg bg-white p-4 shadow">
      <h2 className="mb-2 text-sm font-semibold uppercase text-slate-500">
        Observed screen
      </h2>
      {frame?.id ? (
        <div className="space-y-1 text-sm">
          <div>
            Frame: <span className="font-mono">{frame.id.slice(0, 8)}</span>
          </div>
          <div>
            Captured:{' '}
            {frame.timestamp
              ? new Date(frame.timestamp * 1000).toLocaleTimeString()
              : '-'}
          </div>
          <div>Frames in buffer: 1 (latest only)</div>
        </div>
      ) : (
        <p className="text-sm text-slate-500">No frame captured yet.</p>
      )}
    </section>
  )
}
