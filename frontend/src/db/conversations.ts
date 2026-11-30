import { openDB, type DBSchema } from 'idb'
import type { ChatSession } from '../types/chat'

export interface WizardDraft {
  index: number
  selectedOptionIds: Record<string, string>
  customTexts: Record<string, string>
}

interface AgentLawDB extends DBSchema {
  sessions: {
    key: string
    value: ChatSession
  }
  wizardDrafts: {
    key: string
    value: WizardDraft & { key: string }
  }
}

const dbPromise = openDB<AgentLawDB>('agentlaw-conversations', 2, {
  upgrade(db) {
    if (!db.objectStoreNames.contains('sessions')) db.createObjectStore('sessions', { keyPath: 'id' })
    if (!db.objectStoreNames.contains('wizardDrafts')) db.createObjectStore('wizardDrafts', { keyPath: 'key' })
  },
})

export async function listSessions(): Promise<ChatSession[]> {
  const db = await dbPromise
  return (await db.getAll('sessions')).sort((a, b) => b.updatedAt - a.updatedAt)
}

export async function getSession(id: string): Promise<ChatSession | undefined> {
  return (await dbPromise).get('sessions', id)
}

export async function saveSession(session: ChatSession): Promise<void> {
  await (await dbPromise).put('sessions', session)
}

export async function deleteSession(id: string): Promise<void> {
  await (await dbPromise).delete('sessions', id)
}

export async function saveWizardDraft(key: string, draft: WizardDraft): Promise<void> {
  await (await dbPromise).put('wizardDrafts', { key, ...draft })
}

export async function getWizardDraft(key: string): Promise<WizardDraft | undefined> {
  const value = await (await dbPromise).get('wizardDrafts', key)
  if (!value) return undefined
  const { key: _key, ...draft } = value
  return draft
}

export async function deleteWizardDraft(key: string): Promise<void> {
  await (await dbPromise).delete('wizardDrafts', key)
}
