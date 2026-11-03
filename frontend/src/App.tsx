import ActionLog from './components/ActionLog'
import Controls from './components/Controls'
import IntentDisplay from './components/IntentDisplay'
import LiveView from './components/LiveView'
import MetricsDashboard from './components/MetricsDashboard'
import { useAgentWebSocket } from './hooks/useAgentWebSocket'

export default function App() {
  const { send } = useAgentWebSocket()

  return (
    <div className="mx-auto max-w-5xl p-6">
      <header className="mb-4">
        <h1 className="text-xl font-bold">Concurrent Computer-Use Agent</h1>
        <p className="text-sm text-slate-600">
          Live view of the agent state from the WebSocket stream.
        </p>
      </header>

      <div className="grid gap-4 md:grid-cols-2">
        <div className="space-y-4">
          <LiveView />
          <IntentDisplay />
          <Controls send={send} />
        </div>
        <div className="space-y-4">
          <MetricsDashboard />
          <ActionLog />
        </div>
      </div>
    </div>
  )
}
