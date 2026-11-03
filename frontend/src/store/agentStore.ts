import { create } from 'zustand'

export interface ActionRecord {
  id: string
  action: string
  parameters?: Record<string, unknown>
  confidence?: number
  duration_ms?: number
  timestamp?: number
}

export interface DropRecord {
  id?: string | null
  action?: string | null
  reason: string
  timestamp: number
}

export interface Snapshot {
  type: string
  ts: number
  running: boolean
  intent: { text: string; version: number; final: boolean }
  frame: { id: string | null; timestamp: number | null }
  queue_size: number
  recent_actions: ActionRecord[]
  recent_drops: DropRecord[]
  metrics: {
    inference?: Record<string, unknown>
    executor?: Record<string, unknown>
  }
}

interface AgentState {
  connected: boolean
  snapshot: Snapshot | null
  setConnected: (connected: boolean) => void
  setSnapshot: (snapshot: Snapshot) => void
}

export const useAgentStore = create<AgentState>((set) => ({
  connected: false,
  snapshot: null,
  setConnected: (connected) => set({ connected }),
  setSnapshot: (snapshot) => set({ snapshot }),
}))
