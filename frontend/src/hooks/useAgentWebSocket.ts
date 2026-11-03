import { useEffect, useRef } from 'react'
import { useAgentStore, type Snapshot } from '../store/agentStore'

const WS_URL =
  (import.meta.env.VITE_WS_URL as string | undefined) ?? 'ws://127.0.0.1:8000'

export function useAgentWebSocket() {
  const setConnected = useAgentStore((s) => s.setConnected)
  const setSnapshot = useAgentStore((s) => s.setSnapshot)
  const socketRef = useRef<WebSocket | null>(null)

  useEffect(() => {
    let closed = false
    let retryTimer: number | undefined

    const connect = () => {
      if (closed) return
      const socket = new WebSocket(`${WS_URL}/ws/agent`)
      socketRef.current = socket

      socket.onopen = () => setConnected(true)
      socket.onmessage = (event) => {
        try {
          const data = JSON.parse(event.data) as Snapshot
          if (data.type === 'state') setSnapshot(data)
        } catch {
          // ignore malformed messages
        }
      }
      socket.onclose = () => {
        setConnected(false)
        if (!closed) retryTimer = window.setTimeout(connect, 1500)
      }
      socket.onerror = () => socket.close()
    }

    connect()
    return () => {
      closed = true
      if (retryTimer) window.clearTimeout(retryTimer)
      socketRef.current?.close()
    }
  }, [setConnected, setSnapshot])

  const send = (message: Record<string, unknown>) => {
    const socket = socketRef.current
    if (socket && socket.readyState === WebSocket.OPEN) {
      socket.send(JSON.stringify(message))
      return true
    }
    return false
  }

  return { send }
}
