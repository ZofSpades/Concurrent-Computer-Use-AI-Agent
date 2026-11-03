import { useState } from 'react'
import { useAgentStore } from '../store/agentStore'

interface Props {
  send: (message: Record<string, unknown>) => boolean
}

export default function Controls({ send }: Props) {
  const [text, setText] = useState('')
  const connected = useAgentStore((s) => s.connected)
  const running = useAgentStore((s) => s.snapshot?.running ?? false)

  const submit = (e: React.FormEvent) => {
    e.preventDefault()
    if (!text.trim()) return
    if (send({ type: 'intent', text: text.trim(), is_final: true })) {
      setText('')
    }
  }

  return (
    <section className="rounded-lg bg-white p-4 shadow">
      <div className="mb-2 flex items-center justify-between">
        <h2 className="text-sm font-semibold uppercase text-slate-500">
          Command
        </h2>
        <span
          className={`rounded px-2 py-0.5 text-xs ${
            connected ? 'bg-green-100 text-green-700' : 'bg-red-100 text-red-700'
          }`}
        >
          {connected ? 'connected' : 'offline'}
        </span>
      </div>
      <form onSubmit={submit} className="flex gap-2">
        <input
          value={text}
          onChange={(e) => setText(e.target.value)}
          placeholder="Type a command, e.g. click the submit button"
          className="flex-1 rounded border border-slate-300 px-3 py-2 text-sm"
        />
        <button
          type="submit"
          disabled={!connected}
          className="rounded bg-slate-800 px-4 py-2 text-sm text-white disabled:opacity-40"
        >
          Send
        </button>
      </form>
      <p className="mt-2 text-xs text-slate-500">
        Agent {running ? 'is running' : 'is stopped'}. Text commands use the same
        path as final voice transcripts.
      </p>
    </section>
  )
}
