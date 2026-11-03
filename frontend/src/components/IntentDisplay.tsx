import { useAgentStore } from '../store/agentStore'

export default function IntentDisplay() {
  const snapshot = useAgentStore((s) => s.snapshot)
  const intent = snapshot?.intent

  return (
    <section className="rounded-lg bg-white p-4 shadow">
      <h2 className="mb-2 text-sm font-semibold uppercase text-slate-500">
        Current intent
      </h2>
      {intent?.text ? (
        <div className="space-y-1">
          <p className="text-base">{intent.text}</p>
          <p className="text-xs text-slate-500">
            version {intent.version} · {intent.final ? 'final' : 'partial'}
          </p>
        </div>
      ) : (
        <p className="text-sm text-slate-500">Waiting for a command...</p>
      )}
    </section>
  )
}
