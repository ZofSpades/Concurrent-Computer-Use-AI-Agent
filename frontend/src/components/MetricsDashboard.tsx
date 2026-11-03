import { useAgentStore } from '../store/agentStore'

function num(value: unknown): string {
  if (typeof value === 'number') return Number.isInteger(value) ? `${value}` : value.toFixed(3)
  return '-'
}

export default function MetricsDashboard() {
  const snapshot = useAgentStore((s) => s.snapshot)
  const inference = snapshot?.metrics.inference ?? {}
  const executor = snapshot?.metrics.executor ?? {}

  const rows: [string, unknown][] = [
    ['Inferences started', inference.inferences_started],
    ['Inferences cancelled', inference.inferences_cancelled],
    ['First command latency (ms)', inference.first_command_latency_ms],
    ['Commands queued', inference.commands_queued],
    ['Commands executed', executor.successful_actions],
    ['Stale dropped', executor.stale_commands],
    ['Invalid dropped', executor.validation_failures],
    ['Queue size', snapshot?.queue_size],
  ]

  return (
    <section className="rounded-lg bg-white p-4 shadow">
      <h2 className="mb-2 text-sm font-semibold uppercase text-slate-500">
        Metrics
      </h2>
      <table className="w-full text-sm">
        <tbody>
          {rows.map(([label, value]) => (
            <tr key={label}>
              <td className="py-1 text-slate-600">{label}</td>
              <td className="py-1 text-right font-mono">{num(value)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </section>
  )
}
