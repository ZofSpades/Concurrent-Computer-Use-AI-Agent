import { useAgentStore } from '../store/agentStore'

export default function ActionLog() {
  const snapshot = useAgentStore((s) => s.snapshot)
  const actions = snapshot?.recent_actions ?? []
  const drops = snapshot?.recent_drops ?? []

  return (
    <section className="rounded-lg bg-white p-4 shadow">
      <h2 className="mb-2 text-sm font-semibold uppercase text-slate-500">
        Recent actions
      </h2>
      {actions.length === 0 && (
        <p className="text-sm text-slate-500">No actions yet.</p>
      )}
      <ul className="space-y-1 text-sm">
        {[...actions].reverse().map((a) => (
          <li key={a.id} className="flex items-center justify-between gap-2">
            <span className="font-mono">{a.action}</span>
            <span className="text-xs text-slate-500">
              {a.duration_ms != null ? `${a.duration_ms.toFixed(1)}ms` : ''}
            </span>
          </li>
        ))}
      </ul>

      <h2 className="mb-2 mt-4 text-sm font-semibold uppercase text-slate-500">
        Dropped commands
      </h2>
      {drops.length === 0 && (
        <p className="text-sm text-slate-500">No dropped commands.</p>
      )}
      <ul className="space-y-1 text-sm">
        {[...drops].reverse().slice(0, 8).map((d, i) => (
          <li key={`${d.id}-${i}`} className="flex justify-between gap-2">
            <span className="font-mono">{d.action ?? '-'}</span>
            <span className="text-xs text-red-600">{d.reason}</span>
          </li>
        ))}
      </ul>
    </section>
  )
}
