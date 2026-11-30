import { useEffect, useRef, useState } from 'react'
import ReactMarkdown from 'react-markdown'
import brandMarkLight from './assets/brand-mark-light.png'
import brandMarkDark from './assets/brand-mark-dark.png'
import { ArrowUpRight, Copy, Download, ExternalLink, Globe, Menu, Moon, PanelLeft, Plus, Send, Square, Sun, Trash2, X } from 'lucide-react'
import { chatService, createEmptySession, requestFingerprint } from './services/chatService'
import { deleteSession, deleteWizardDraft, getWizardDraft, listSessions, saveSession, saveWizardDraft } from './db/conversations'
import { sampleQuestions } from './mocks/fixtures'
import type { ChatMessage, ChatSession, Citation, Evidence, SystemMetadata, WebExtractedItem } from './types/chat'
import './App.css'

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

function preprocessMarkdown(content: string): string {
  return content
    .replace(/([^\n])\s+(Ý\s+\d+\.)/g, '$1\n\n$2')
    .replace(/([^\n])\s+(Căn cứ pháp lý\s*[:：]|Lưu ý\s*[:：])/g, '$1\n\n$2')
    .replace(/^(Ý\s+\d+\.)/gm, '**$1**')
    .replace(/^(Căn cứ pháp lý\s*[:：]|Lưu ý\s*[:：])/gm, '**$1**')
}

function extractEffectiveDateFromExcerpt(excerpt: string): { cleanExcerpt: string; effectiveDateBadge: string | null } {
  const match = excerpt.match(/\(Hiệu lực văn bản từ\s+[\d\-/]+\)\s*$/i)
  if (!match) return { cleanExcerpt: excerpt, effectiveDateBadge: null }
  return {
    cleanExcerpt: excerpt.slice(0, match.index).trimEnd(),
    effectiveDateBadge: match[0].replace(/^\(|\)$/g, '').trim(),
  }
}

function cleanContextCitation(raw: string): string {
  let clean = raw
    .replace(/^-(?:\s*)(AMENDS|MODIFIES|SUPPLEMENTS)\s*:\s*/i, 'Sửa đổi, bổ sung: ')
    .replace(/^-(?:\s*)GUIDES\s*:\s*/i, 'Hướng dẫn thi hành: ')
    .replace(/^-(?:\s*)(REPLACES|REPEALS)\s*:\s*/i, 'Thay thế / Bãi bỏ: ')
    .trim()
  const half = Math.ceil(clean.length / 2)
  if (clean.length > 4 && clean.slice(0, half).trim() === clean.slice(half).trim()) {
    clean = clean.slice(0, half).trim()
  }
  return clean
}

// Recognize only the historical UI-generated clarification placeholder.
// Preserve actual answer text and evidence, including completed clarification replies.
function visibleAnswerContent(message: ChatMessage): string {
  if (message.clarification?.status !== 'completed') return message.content
  const legacyPlaceholder = /^### Đã xác nhận làm rõ\r?\n(?:- \*\*[^\r\n]+\*\*\r?\n)*\r?\n\*Đang gửi phản hồi làm rõ đến (?:AgentLaw|LexAsk)\.\.\.\*\s*$/
  return legacyPlaceholder.test(message.content) && message.clarification.completedSummary
    ? ''
    : message.content.replace(/\r?\n\r?\n\*Đang gửi phản hồi làm rõ đến (?:AgentLaw|LexAsk)\.\.\.\*\s*$/, '')
}

function renderHighlightedExcerpt(text: string, excerpt?: string) {
  if (!excerpt) return text
  const start = text.indexOf(excerpt)
  if (start < 0) return text
  const end = start + excerpt.length
  return <>{text.slice(0, start)}<mark>{text.slice(start, end)}</mark>{text.slice(end)}</>
}

function hasRealAnswer(message: ChatMessage): boolean {
  if (message.clarification?.status === 'pending') return false
  const stripped = visibleAnswerContent(message).trim()
  if (!stripped) return false
  if (stripped.length < 60 && !message.evidences?.length && !message.webContext?.length) return false
  return true
}

function isInstructionalOption(label: string, requiresInput?: boolean): boolean {
  if (requiresInput) return true
  return /^(nêu rõ|chọn số hiệu|nhập\s+|bổ sung\s+)/i.test(label.trim())
}

// ---------------------------------------------------------------------------
// Popover
// ---------------------------------------------------------------------------

function MetadataPopover({
  label,
  isMock,
  documents,
}: {
  label: string
  isMock: boolean
  documents?: string[]
}) {
  const [open, setOpen] = useState(false)
  const ref = useRef<HTMLDivElement>(null)
  const docList = documents ?? []

  useEffect(() => {
    if (!open) return
    const handler = (e: MouseEvent) => {
      if (ref.current && !ref.current.contains(e.target as Node)) setOpen(false)
    }
    document.addEventListener('mousedown', handler)
    return () => document.removeEventListener('mousedown', handler)
  }, [open])

  return (
    <div className="metadata-popover-wrap" ref={ref}>
      <button
        type="button"
        className="metadata-pill"
        onClick={() => setOpen((o) => !o)}
        aria-expanded={open}
        aria-haspopup="true"
      >
        <span>{label}</span>
        {isMock && <span className="mock-label"> · Mock</span>}
      </button>
      {open && (
        <div className="metadata-popover" role="tooltip">
          <div className="metadata-popover-title">Phạm vi văn bản pháp lý ({docList.length})</div>
          {!docList.length && <p>Chưa có thông tin phạm vi văn bản.</p>}
          <ul className="metadata-popover-list">
            {docList.map((doc) => (
              <li key={doc}>{doc}</li>
            ))}
          </ul>
        </div>
      )}
    </div>
  )
}

// ---------------------------------------------------------------------------
// Sidebar
// ---------------------------------------------------------------------------

function Sidebar({
  sessions,
  activeId,
  onNew,
  onSelect,
  onDelete,
  open,
  onClose,
  onToggleDesktop,
  theme,
  onToggleTheme,
}: {
  sessions: ChatSession[]
  activeId: string | null
  onNew: () => void
  onSelect: (id: string) => void
  onDelete: (id: string) => void
  open: boolean
  onClose: () => void
  onToggleDesktop: () => void
  theme: 'light' | 'dark'
  onToggleTheme: () => void
}) {
  return (
    <aside className={`sidebar ${open ? 'open' : ''}`}>
      <button className="sidebar-close" type="button" onClick={onClose} aria-label="Đóng sidebar"><X size={18} /></button>
      <button className="sidebar-toggle-desktop" type="button" onClick={onToggleDesktop} aria-label="Thu gọn sidebar">
        <PanelLeft size={18} />
      </button>
      <div className="brand">
        <img className="brand-mark" src={theme === 'dark' ? brandMarkDark : brandMarkLight} alt="" />
        <span>LexAsk</span>
      </div>
      <button className="new-chat" type="button" onClick={onNew}>
        <Plus size={17} />
        <span>Hội thoại mới</span>
      </button>
      <div className="history-label">Lịch sử hội thoại</div>
      <div className="history-list">
        {sessions.map((session) => (
          <div
            className={`history-item ${session.id === activeId ? 'active' : ''}`}
            key={session.id}
          >
            <button type="button" className="history-select" onClick={() => onSelect(session.id)}>
              <span>▢</span>
              <span>{session.title}</span>
            </button>
            <button
              type="button"
              className="delete-session"
              aria-label={`Xóa ${session.title}`}
              onClick={() => onDelete(session.id)}
            >
              <Trash2 size={14} />
            </button>
          </div>
        ))}
      </div>
      <div className="sidebar-footer">
        <button className="theme-toggle" type="button" onClick={onToggleTheme} aria-label={`Chuyển sang giao diện ${theme === 'light' ? 'tối' : 'sáng'}`}>
          {theme === 'light' ? <Moon size={15} /> : <Sun size={15} />}
          <span>{theme === 'light' ? 'Chế độ tối' : 'Chế độ sáng'}</span>
        </button>

      </div>
    </aside>
  )
}

// ---------------------------------------------------------------------------
// Composer
// ---------------------------------------------------------------------------

function Composer({
  value,
  onChange,
  onSend,
  onAbort,
  compact = false,
  loading = false,
  stopping = false,
}: {
  value: string
  onChange: (value: string) => void
  onSend: () => void
  onAbort: () => void
  compact?: boolean
  loading?: boolean
  stopping?: boolean
}) {
  const textareaRef = useRef<HTMLTextAreaElement>(null)

  const onKeyDown = (event: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (event.nativeEvent.isComposing || event.keyCode === 229) return
    if (event.key === 'Enter' && !event.shiftKey) {
      event.preventDefault()
      if (!loading && !stopping && value.trim()) onSend()
    }
  }

  useEffect(() => {
    const el = textareaRef.current
    if (!el) return
    el.style.height = 'auto'
    el.style.height = `${Math.min(el.scrollHeight, 160)}px`
  }, [value])

  return (
    <div className={compact ? 'composer compact' : 'composer'}>
      <textarea
        ref={textareaRef}
        value={value}
        onChange={(event) => onChange(event.target.value)}
        onKeyDown={onKeyDown}
        disabled={false}
        rows={1}
        aria-label="Nhập câu hỏi"
        placeholder="Nhập câu hỏi của bạn..."
      />


      {loading ? (
        <button
          className="send-button abort-button"
          type="button"
          onClick={onAbort}
          disabled={stopping}
          aria-label="Dừng tạo câu trả lời"
          title="Dừng tạo câu trả lời"
        >
          <Square size={12} fill="currentColor" />
        </button>
      ) : (
        <button
          className="send-button"
          type="button"
          onClick={onSend}
          disabled={!value.trim() || stopping}
          aria-label="Gửi câu hỏi"
        >
          <Send size={16} />
        </button>
      )}
    </div>
  )
}

// ---------------------------------------------------------------------------
// Clarification Wizard
// ---------------------------------------------------------------------------

function ClarificationWizard({ message, onConfirm, disabled }: {
  message: ChatMessage
  onConfirm: (msg: ChatMessage, payload: string, summary: string) => void
  disabled: boolean
}) {
  const questions = message.clarification!.questions
  const draftKey = `${message.id}|${questions.map((q) => q.id).join(',')}`
  const [selectedOptionIds, setSelectedOptionIds] = useState<Record<string, string>>({})
  const [customTexts, setCustomTexts] = useState<Record<string, string>>({})
  const [ready, setReady] = useState(false)
  const [storageError, setStorageError] = useState(false)
  useEffect(() => {
    let active = true
    void getWizardDraft(draftKey).then((draft) => {
      if (!active) return
      setSelectedOptionIds(draft?.selectedOptionIds ?? {})
      setCustomTexts(draft?.customTexts ?? {})
      setReady(true)
    }).catch(() => { if (active) { setStorageError(true); setReady(true) } })
    return () => { active = false }
  }, [draftKey])
  useEffect(() => {
    if (ready) void saveWizardDraft(draftKey, { index: 0, selectedOptionIds, customTexts }).catch(() => setStorageError(true))
  }, [ready, draftKey, selectedOptionIds, customTexts])
  const resolved = (q: typeof questions[number]) => {
    const option = q.options.find((o) => o.id === selectedOptionIds[q.id])
    if (!option || option.allowCustomText || isInstructionalOption(option.label, option.requiresInput)) return (customTexts[q.id] ?? '').trim()
    return option.label
  }
  const items = questions.map(resolved)
  const confirm = () => {
    if (!ready || disabled || !items.length || items.some((v) => !v)) return
    onConfirm(message, items.length === 1 ? items[0] : items.map((v, i) => `${i + 1}) ${v}`).join('\n'), questions.length === 1 ? items[0] : questions.map((q, i) => `${q.question}: ${items[i]}`).join('; '))
  }
  return <div className={`clarification-card ${questions.length === 1 ? 'quick-clarification' : ''}`}>
    <div className="clarification-summary">Cần làm rõ {questions.length > 1 ? `${questions.length} thông tin` : 'thông tin'} trước khi tiếp tục.</div>
    {questions.map((q, i) => {
      const option = q.options.find((o) => o.id === selectedOptionIds[q.id])
      const custom = !option || option.allowCustomText || isInstructionalOption(option.label, option.requiresInput)
      return <div className="wizard-question" key={q.id}>
        <h3>{questions.length > 1 ? `${i + 1}. ` : ''}{q.question}</h3>
        <div className="wizard-options">
          {q.options.map((o) => <button type="button" key={o.id} disabled={!ready || disabled} aria-pressed={option?.id === o.id} className={`wizard-option ${option?.id === o.id ? 'selected' : ''}`} onClick={() => { setSelectedOptionIds((prev) => ({ ...prev, [q.id]: o.id })); setCustomTexts((prev) => ({ ...prev, [q.id]: '' })); if (questions.length === 1 && !o.allowCustomText && !isInstructionalOption(o.label, o.requiresInput)) onConfirm(message, o.label, o.label) }}><span className="radio-mark"/><span><strong>{o.label}</strong>{o.description && <small>{o.description}</small>}</span></button>)}
          {(custom && (questions.length > 1 || !!option || !q.options.length)) && <textarea className="custom-answer" aria-label={q.question} disabled={!ready || disabled} value={customTexts[q.id] ?? ''} onChange={(e) => setCustomTexts((prev) => ({ ...prev, [q.id]: e.target.value }))} placeholder={option?.placeholder || 'Nhập câu trả lời của bạn...'}/>}
        </div>
      </div>
    })}
    {questions.length === 1 && <p className="clarification-hint">Bạn cũng có thể nhập câu trả lời bên dưới.</p>}
    {(questions.length > 1 || questions.some((q) => !q.options.length || q.options.some((o) => o.id === selectedOptionIds[q.id] && (o.allowCustomText || isInstructionalOption(o.label, o.requiresInput))))) && <div className="wizard-question"><div className="wizard-actions"><button className="wizard-confirm" type="button" disabled={!ready || disabled || !items.length || items.some((v) => !v)} onClick={confirm}>Xác nhận ({items.filter(Boolean).length}/{questions.length})</button></div>{storageError && <p>Không thể lưu bản nháp trên thiết bị này.</p>}</div>}
  </div>
}

// ---------------------------------------------------------------------------
// Citation Drawer Body
// ---------------------------------------------------------------------------

function CitationDrawerContent({
  citation,
  isContextType,
  copiedCitation,
  onCopy,
}: {
  citation: Citation
  isContextType: boolean
  copiedCitation: boolean
  onCopy: (text: string) => void
}) {
  const { cleanExcerpt, effectiveDateBadge } = extractEffectiveDateFromExcerpt(citation.excerpt ?? '')

  const titleIsDuplicate =
    citation.documentName &&
    citation.title &&
    (citation.documentName.includes(citation.title) ||
      citation.title.includes(citation.documentName) ||
      citation.documentName.trim() === citation.title.trim())

  const hasRelations = citation.relations && citation.relations.length > 0
  const hasExcerpt = cleanExcerpt?.trim().length > 0

  return (
    <div className="drawer-content">
      <div className="drawer-pills">
        <span>{citation.sourceLabel}</span>
        {isContextType ? (
          <span className="status-context">⚖ Quan hệ pháp lý</span>
        ) : (
          <span className={citation.effectiveStatus === 'confirmed' ? 'status-confirmed' : 'status-provisional'}>
            ● {citation.effectiveStatus === 'confirmed' ? 'Hiệu lực đã xác minh' : 'Cần đối chiếu hiệu lực'}
          </span>
        )}
        {effectiveDateBadge && (
          <span className="status-effective-date">{effectiveDateBadge}</span>
        )}
      </div>

      <h3>{citation.documentName}</h3>
      {!titleIsDuplicate && <div className="source-status">{citation.title}</div>}

      {hasExcerpt && (
        <div className="drawer-excerpt">
          <strong>Nguyên văn trọng tâm</strong>
          <p>
            {renderHighlightedExcerpt(cleanExcerpt, citation.highlightedExcerpt)}
          </p>
        </div>
      )}

      {(hasExcerpt || citation.documentName) && (
        <button
          type="button"
          className="copy-citation"
          onClick={() => onCopy(cleanExcerpt || citation.documentName || '')}
        >
          {copiedCitation ? <span className="copy-feedback">✓ Đã sao chép</span> : <><Copy size={14} /> Chép trích dẫn</>}
        </button>
      )}

      {hasRelations && (
        <div className="legal-relations">
          <h4>Quan hệ pháp lý liên quan</h4>
          <ul>{citation.relations!.map((relation, index) => (
            <li key={`${relation.relationType}-${relation.citation}-${index}`}>
              <strong>{relation.title || relation.relationType || 'Quan hệ pháp lý'}</strong>
              {relation.citation && <span> — {relation.citation}</span>}
              {relation.excerpt && <p>{relation.excerpt}</p>}
              {relation.effectiveDate && <small>Hiệu lực: {relation.effectiveDate}</small>}
            </li>
          ))}</ul>
        </div>
      )}

      {safeExternalUrl(citation.sourceUrl) && (
        <a className="source-link" href={safeExternalUrl(citation.sourceUrl)} target="_blank" rel="noreferrer">Mở nguồn gốc VBPL ↗</a>
      )}
    </div>
  )
}

// ---------------------------------------------------------------------------
// App
// ---------------------------------------------------------------------------

function safeExternalUrl(value?: string) {
  try { const url = new URL(value ?? ''); return ['https:', 'http:'].includes(url.protocol) ? url.href : undefined } catch { return undefined }
}

function SourceFavicon({ url }: { url: string }) {
  const [failed, setFailed] = useState(false)
  const safe = safeExternalUrl(url)
  if (!safe || failed) return <Globe size={14} />
  return <img className="source-favicon" src={new URL('/favicon.ico', safe).href} alt="" loading="lazy" referrerPolicy="no-referrer" onError={() => setFailed(true)} />
}

function SourceCluster({ items }: { items: WebExtractedItem[] }) {
  const unique = new Map<string, string>()
  for (const item of items) {
    const safe = safeExternalUrl(item.url)
    if (safe) unique.set(new URL(safe).hostname, safe)
  }
  return <span className="source-cluster">{Array.from(unique.entries()).slice(0, 3).map(([domain, url]) => <SourceFavicon key={domain} url={url} />)}</span>
}

function WebDrawer({ items }: { items: WebExtractedItem[] }) {
  return <div className="web-drawer-list"><p className="web-drawer-note">Nguồn bên ngoài cần được đối chiếu với văn bản gốc trước khi áp dụng.</p>{items.map(item => <div className="web-source-row" key={item.id}>
    <div className="web-source-domain"><SourceFavicon url={item.url}/><span>{item.sourceDomain}</span>{item.date && <small>{item.date}</small>}</div>
    {safeExternalUrl(item.url) ? <a href={safeExternalUrl(item.url)} target="_blank" rel="noreferrer">{item.title}<ExternalLink size={13}/></a> : <span>{item.title}</span>}
    {(!!item.extractedPoints?.length || item.warning || item.authorityTier === 'official') && <details><summary>Thông tin nguồn</summary>{item.sourceRole === 'legal_text' ? <p>Văn bản pháp luật từ nguồn chính thức</p> : <p>Nguồn tham khảo{item.authorityTier === 'official' ? ' từ cổng cơ quan nhà nước' : ''}</p>}{item.extractedPoints?.map((point, i) => <p key={i}>{point}</p>)}{item.warning && <p>{item.warning}</p>}</details>}
  </div>)}</div>
}

function App() {
  const [sessions, setSessions] = useState<ChatSession[]>([])
  const [activeId, setActiveId] = useState<string | null>(null)
  const [composerDrafts, setComposerDrafts] = useState<Record<string, string>>({})
  const editedDrafts = useRef(new Set<string>())
  const currentDrafts = useRef<Record<string, string>>({})
  const draftId = activeId ?? 'home'
  const input = composerDrafts[draftId] ?? ''
  const updateDraft = (id: string, value: string) => {
    editedDrafts.current.add(id)
    currentDrafts.current[id] = value
    setComposerDrafts((prev) => ({ ...prev, [id]: value }))
    void saveWizardDraft(`composer:${id}`, { index: 0, selectedOptionIds: {}, customTexts: { text: value } }).catch(console.error)
  }
  const setInput = (value: string) => updateDraft(draftId, value)
  useEffect(() => {
    let active = true
    void getWizardDraft(`composer:${draftId}`).then((draft) => {
      if (active && !editedDrafts.current.has(draftId)) {
        currentDrafts.current[draftId] = draft?.customTexts.text ?? ''
        setComposerDrafts((prev) => ({ ...prev, [draftId]: currentDrafts.current[draftId] }))
      }
    }).catch(console.error)
    return () => { active = false }
  }, [draftId])
  const [loadingControllers, setLoadingControllers] = useState<Record<string, AbortController>>({})
  const [stoppingSessions, setStoppingSessions] = useState<Record<string, boolean>>({})
  const [stoppedSessions, setStoppedSessions] = useState<Record<string, { question: string; answer?: string }>>({})
  const busySessions = useRef(new Set<string>())
  const requestVersions = useRef<Record<string, number>>({})
  const requestQuestions = useRef<Record<string, string>>({})
  const requestAnswers = useRef<Record<string, string>>({})
  const cancelledRequests = useRef<Set<string>>(new Set())
  const inFlightFingerprints = useRef<Set<string>>(new Set())
  const [theme, setTheme] = useState<'light' | 'dark'>(() => {
    try { return (localStorage.getItem('lexask-theme') as 'light' | 'dark') || 'light' } catch { return 'light' }
  })
  const [sidebarOpen, setSidebarOpen] = useState(false)
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false)
  const [metadata, setMetadata] = useState<SystemMetadata | null>(null)
  const [drawerMessage, setDrawerMessage] = useState<ChatMessage | null>(null)
  const [originalCollapsed, setOriginalCollapsed] = useState(false)
  const [drawerKind, setDrawerKind] = useState<'legal' | 'web' | null>(null)
  const originalRef = useRef<HTMLDivElement>(null)
  const chatScrollRef = useRef<HTMLElement>(null)
  const [selectedCitation, setSelectedCitation] = useState<Citation | null>(null)
  const [selectedCitationIsContext, setSelectedCitationIsContext] = useState(false)
  const [copiedId, setCopiedId] = useState<string | null>(null)
  const [copiedCitation, setCopiedCitation] = useState(false)
  const booted = useRef(false)

  useEffect(() => {
    document.documentElement.dataset.theme = theme
    try { localStorage.setItem('lexask-theme', theme) } catch { /* storage unavailable */ }
  }, [theme])

  useEffect(() => {
    if (booted.current) return
    booted.current = true
    void listSessions().then((loaded) => {
      const normalized = loaded.filter(session => session.messages.length > 0).map((session) => {
        const firstQuestion = session.messages.find((message) => message.role === 'user')?.content?.trim()
        const fallbackTitle = firstQuestion ? (firstQuestion.length > 38 ? `${firstQuestion.slice(0, 38)}…` : firstQuestion) : 'Cuộc trò chuyện mới'
        return {
          ...session,
          title: session.title && session.title.trim().length > 1 && session.title.trim() !== 'N...'
            ? session.title
            : fallbackTitle,
        }
      })
      setSessions(normalized)
      normalized.forEach((session) => { if (session.title !== loaded.find((item) => item.id === session.id)?.title) void saveSession(session) })
    })
    void chatService.getSystemMetadata().then(setMetadata)
  }, [])

  const activeLoading = activeId !== null && activeId in loadingControllers
  const activeStopping = activeId !== null && Boolean(stoppingSessions[activeId])
  const activeStopped = activeId !== null && Boolean(stoppedSessions[activeId])
  const retryInterrupted = () => {
    const stopped = activeId ? stoppedSessions[activeId] : undefined
    if (stopped?.question) {
      const pending = activeSession ? [...activeSession.messages].reverse().find((m) => m.clarification?.status === 'pending') : undefined
      if (pending && stopped.answer) void confirmClarification(pending, stopped.answer, stopped.answer)
      else void sendQuestion(stopped.question, activeId ?? undefined)
    }
  }
  const activeSession = sessions.find((s) => s.id === activeId) ?? null

  const persist = async (session: ChatSession) => {
    await saveSession(session)
    setSessions((current) => [session, ...current.filter((s) => s.id !== session.id)])
  }

  const selectSession = (id: string) => {
    setActiveId(id)
    setSelectedCitation(null)
    setDrawerKind(null)
    setDrawerMessage(null)
    setSidebarOpen(false)
  }

  const createSession = () => {
    setActiveId(null)
    setSelectedCitation(null)
    setDrawerKind(null)
    setDrawerMessage(null)
    updateDraft('home', '')
    setSidebarOpen(false)
  }

  const deleteSessionById = async (id: string) => {
    if (busySessions.current.has(id)) return
    await deleteSession(id)
    await deleteWizardDraft(`composer:${id}`).catch(() => undefined)
    setSessions((current) => {
      const remaining = current.filter((s) => s.id !== id)
      if (activeId === id) {
        const next = remaining[0]
        setActiveId(next ? next.id : null)
        setSelectedCitation(null)
    setDrawerKind(null)
    setDrawerMessage(null)
      }
      return remaining
    })
  }

  const abortSession = (sessionId: string) => {
    const controller = loadingControllers[sessionId]
    if (!controller || stoppingSessions[sessionId]) return
    const requestKey = `${sessionId}:${requestVersions.current[sessionId] ?? 0}`
    cancelledRequests.current.add(requestKey)
    setStoppingSessions((prev) => ({ ...prev, [sessionId]: true }))
    setStoppedSessions((prev) => ({ ...prev, [sessionId]: { question: requestQuestions.current[requestKey] ?? '', answer: requestAnswers.current[requestKey] } }))
    controller.abort()
  }

  const handleAbort = () => {
    if (activeId) abortSession(activeId)
  }

  const sendQuestion = async (question = input, overrideSessionId?: string) => {
    const text = question.trim()
    if (!text) return

    let session = overrideSessionId
      ? (sessions.find((s) => s.id === overrideSessionId) ?? activeSession)
      : activeSession

    if (!session) {
      if (busySessions.current.has('home')) return
      session = createEmptySession()
      session.title = text
    }

    const pending = [...session.messages].reverse().find((m) => m.clarification?.status === 'pending')
    if (pending && session.id === activeId) {
      await confirmClarification(pending, text, text, true)
      return
    }
    const targetSessionId = session.id
    if (busySessions.current.has(targetSessionId)) return
    busySessions.current.add(targetSessionId)
    if (!activeSession) busySessions.current.add('home')
    setStoppedSessions((prev) => { const next = { ...prev }; delete next[targetSessionId]; return next })
    setStoppingSessions((prev) => { const next = { ...prev }; delete next[targetSessionId]; return next })
    const requestVersion = (requestVersions.current[targetSessionId] ?? 0) + 1
    requestVersions.current[targetSessionId] = requestVersion
    const requestKey = `${targetSessionId}:${requestVersion}`
    requestQuestions.current[requestKey] = text
    const fingerprint = `${targetSessionId}|${requestFingerprint(text, '', 'question')}`
    inFlightFingerprints.current.add(fingerprint)

    const userMessage: ChatMessage = {
      id: crypto.randomUUID(),
      role: 'user',
      content: text,
      createdAt: Date.now(),
    }
    const nextSession: ChatSession = {
      ...session,
      title:
        session.messages.length === 0
          ? text
          : session.title,
      messages: [...session.messages, userMessage],
      updatedAt: Date.now(),
    }
    setActiveId(targetSessionId)
    updateDraft(draftId, '')
    if (draftId !== targetSessionId) updateDraft(targetSessionId, '')

    const controller = new AbortController()
    setLoadingControllers((prev) => ({ ...prev, [targetSessionId]: controller }))

    try {
      await persist(nextSession)
      const answer = await chatService.sendMessage(nextSession, text, undefined, controller.signal)
      if (cancelledRequests.current.has(requestKey) || requestVersions.current[targetSessionId] !== requestVersion) return
      const latestSession = await import('./db/conversations').then((m) =>
        m.getSession(targetSessionId),
      )
      if (cancelledRequests.current.has(requestKey) || requestVersions.current[targetSessionId] !== requestVersion) return
      const baseMessages = latestSession?.messages ?? nextSession.messages
      const completed: ChatSession = {
        ...(latestSession ?? nextSession),
        conversationContext: nextSession.conversationContext,
        plannerState: nextSession.plannerState,
        messages: [...baseMessages, answer.clarification ? { ...answer, clarificationOriginalQuestion: text } : answer],
        updatedAt: Date.now(),
      }
      await persist(completed)
    } catch (err: unknown) {
      if (controller.signal.aborted || (err instanceof DOMException && err.name === 'AbortError')) {
        setStoppedSessions((prev) => ({ ...prev, [targetSessionId]: { question: requestQuestions.current[requestKey] ?? text } }))
        return
      }
      const errMsg = err instanceof Error ? err.message : String(err)
      const errorMsg: ChatMessage = {
        id: crypto.randomUUID(),
        role: 'assistant',
        content: `⚠️ **Lỗi kết nối hoặc xử lý:**\n\n${errMsg}`,
        createdAt: Date.now(),
      }
      const latestSession = await import('./db/conversations').then((m) =>
        m.getSession(targetSessionId),
      )
      const baseMessages = latestSession?.messages ?? nextSession.messages
      await persist({
        ...(latestSession ?? nextSession),
        messages: [...baseMessages, errorMsg],
        updatedAt: Date.now(),
      })
    } finally {
      busySessions.current.delete(targetSessionId)
      if (!activeSession) busySessions.current.delete('home')
      inFlightFingerprints.current.delete(fingerprint)
      delete requestQuestions.current[requestKey]
      delete requestAnswers.current[requestKey]
      cancelledRequests.current.delete(requestKey)
      setLoadingControllers((prev) => {
        const next = { ...prev }
        delete next[targetSessionId]
        return next
      })
      setStoppingSessions((prev) => { const next = { ...prev }; delete next[targetSessionId]; return next })
    }
  }

  const confirmClarification = async (
    message: ChatMessage,
    userAnswerPayload: string,
    displaySummary: string,
    fromComposer = false,
  ) => {
    if (!activeSession) return
    const targetSessionId = activeSession.id
    if (busySessions.current.has(targetSessionId) || message.clarification?.status !== 'pending') return
    const msgIdx = activeSession.messages.findIndex((m) => m.id === message.id)
    const precedingUserMsg = (
      msgIdx > 0 ? activeSession.messages.slice(0, msgIdx) : activeSession.messages
    )
      .slice()
      .reverse()
      .find((m) => m.role === 'user')
    const originalQuestion = message.clarificationOriginalQuestion ?? precedingUserMsg?.content ?? ''
    if (!originalQuestion || msgIdx < 0) return
    busySessions.current.add(targetSessionId)
    setStoppedSessions((prev) => { const next = { ...prev }; delete next[targetSessionId]; return next })
    setStoppingSessions((prev) => { const next = { ...prev }; delete next[targetSessionId]; return next })
    const requestVersion = (requestVersions.current[targetSessionId] ?? 0) + 1
    requestVersions.current[targetSessionId] = requestVersion
    const requestKey = `${targetSessionId}:${requestVersion}`
    requestQuestions.current[requestKey] = originalQuestion
    requestAnswers.current[requestKey] = userAnswerPayload
    const fingerprint = `${targetSessionId}|${requestFingerprint(
      originalQuestion,
      userAnswerPayload,
      'clarification',
    )}`
    inFlightFingerprints.current.add(fingerprint)

    const nextSession: ChatSession = { ...activeSession }
    if (fromComposer) updateDraft(targetSessionId, '')

    const controller = new AbortController()
    setLoadingControllers((prev) => ({ ...prev, [targetSessionId]: controller }))

    try {
      const answer = await chatService.sendMessage(
        nextSession,
        originalQuestion,
        userAnswerPayload,
        controller.signal,
      )
      if (cancelledRequests.current.has(requestKey) || requestVersions.current[targetSessionId] !== requestVersion) return
      const latestSession = await import('./db/conversations').then((m) =>
        m.getSession(targetSessionId),
      )
      if (cancelledRequests.current.has(requestKey) || requestVersions.current[targetSessionId] !== requestVersion) return
      const baseMessages = latestSession?.messages ?? activeSession.messages
      const completedMessages = baseMessages.map((m) => m.id === message.id && m.clarification ? {
        ...m, clarification: { ...m.clarification, status: 'completed' as const, completedSummary: displaySummary },
      } : m)
      const userReply: ChatMessage = { id: crypto.randomUUID(), role: 'user', content: displaySummary, createdAt: Date.now() }
      await persist({
        ...(latestSession ?? nextSession),
        conversationContext: nextSession.conversationContext,
        plannerState: nextSession.plannerState,
        messages: [...completedMessages, userReply, answer.clarification ? { ...answer, clarificationOriginalQuestion: originalQuestion } : answer],
        updatedAt: Date.now(),
      })
      void deleteWizardDraft(`${message.id}|${message.clarification!.questions.map((q) => q.id).join(',')}`).catch(console.error)
    } catch (err: unknown) {
      if (controller.signal.aborted || (err instanceof DOMException && err.name === 'AbortError')) {
        setStoppedSessions((prev) => ({ ...prev, [targetSessionId]: { question: originalQuestion, answer: userAnswerPayload } }))
        return
      }
      if (fromComposer && !currentDrafts.current[targetSessionId]) updateDraft(targetSessionId, userAnswerPayload)
      const errMsg = err instanceof Error ? err.message : String(err)
      const errorMsg: ChatMessage = {
        id: crypto.randomUUID(),
        role: 'assistant',
        content: `⚠️ **Không thể hoàn tất bước làm rõ:**\n\n${errMsg}`,
        createdAt: Date.now(),
      }
      const latestSession = await import('./db/conversations').then((m) =>
        m.getSession(targetSessionId),
      )
      const baseMessages = latestSession?.messages ?? nextSession.messages
      await persist({
        ...(latestSession ?? nextSession),
        messages: [...baseMessages, errorMsg],
        updatedAt: Date.now(),
      })
    } finally {
      busySessions.current.delete(targetSessionId)
      inFlightFingerprints.current.delete(fingerprint)
      delete requestQuestions.current[requestKey]
      delete requestAnswers.current[requestKey]
      cancelledRequests.current.delete(requestKey)
      setLoadingControllers((prev) => {
        const next = { ...prev }
        delete next[targetSessionId]
        return next
      })
      setStoppingSessions((prev) => { const next = { ...prev }; delete next[targetSessionId]; return next })
    }
  }

  const copyAnswer = async (id: string, content: string) => {
    await navigator.clipboard.writeText(content)
    setCopiedId(id)
    window.setTimeout(() => setCopiedId((curr) => (curr === id ? null : curr)), 2000)
  }

  const copyCitationText = async (text: string) => {
    await navigator.clipboard.writeText(text)
    setCopiedCitation(true)
    window.setTimeout(() => setCopiedCitation(false), 2000)
  }

  const exportAnswer = async (message: ChatMessage) => {
    await chatService.exportToDocx(message.id, message.content)
  }

  const closeDrawer = () => { setDrawerKind(null); setDrawerMessage(null); setSelectedCitation(null) }
  useEffect(() => {
    if (!drawerKind) return
    const handler = (event: KeyboardEvent) => { if (event.key === 'Escape') { setDrawerKind(null); setDrawerMessage(null); setSelectedCitation(null) } }
    window.addEventListener('keydown', handler)
    return () => window.removeEventListener('keydown', handler)
  }, [drawerKind])
  useEffect(() => {
    if (chatScrollRef.current) chatScrollRef.current.scrollTop = chatScrollRef.current.scrollHeight
  }, [activeId, activeSession?.messages.length, activeLoading, activeStopped])
  const openEvidence = (message: ChatMessage, evidence: Evidence) => {
    const isCtx = evidence.type === 'context'
    const cleanedExcerpt = evidence.excerpt
      ? isCtx
        ? cleanContextCitation(evidence.excerpt)
        : evidence.excerpt
      : null
    const backendCitation = message.citations?.find((item) => item.id === evidence.id || item.evidence_id === evidence.id)
    const citation = backendCitation ?? {
      id: evidence.id,
      title: evidence.title,
      documentName: isCtx ? cleanContextCitation(evidence.citation) : evidence.citation,
      sourceLabel: evidence.source === 'vbpl' ? 'CSDL VBPL' : evidence.source === 'web' ? 'Nguồn Web' : evidence.source === 'internal' ? 'Kho nội bộ' : 'Nguồn chưa xác định',
      effectiveStatus: evidence.effectiveStatus ?? 'unknown',
      excerpt: cleanedExcerpt,
      highlightedExcerpt: evidence.title,
      sourceUrl: evidence.sourceUrl,
      relations: evidence.relations,
    }
    setDrawerMessage(message)
    setDrawerKind('legal')
    setOriginalCollapsed(false)
    setSelectedCitation(citation)
    setCopiedCitation(false)
    setSelectedCitationIsContext(isCtx)
  }

  return (
    <div className={`app-shell ${sidebarCollapsed ? 'sidebar-collapsed' : ''} ${drawerKind ? `drawer-open drawer-${drawerKind}-open` : ''}`}>
      <Sidebar
        sessions={sessions}
        activeId={activeId}
        onNew={createSession}
        onSelect={selectSession}
        onDelete={(id) => void deleteSessionById(id)}
        open={sidebarOpen}
        onClose={() => setSidebarOpen(false)}
        onToggleDesktop={() => setSidebarCollapsed(true)}
        theme={theme}
        onToggleTheme={() => setTheme((current) => current === 'light' ? 'dark' : 'light')}
      />

      <main className="main-area">
        <header className="top-header">
          <button className="mobile-menu" type="button" onClick={() => setSidebarOpen(true)} aria-label="Mở sidebar"><Menu size={18} /></button>
          {sidebarCollapsed && (
            <button className="desktop-reopen" type="button" onClick={() => setSidebarCollapsed(false)} aria-label="Mở lại sidebar">
              <PanelLeft size={18} />
            </button>
          )}
          <div className="header-title">LexAsk</div>
          <div className="header-status">
            {metadata?.readiness === 'offline' ? (
              <span className="offline-status" role="status">Mất kết nối</span>
            ) : (
              <MetadataPopover
                label={metadata?.internalDataLabel ?? 'Dữ liệu pháp luật Việt Nam'}
                isMock={metadata?.isMock ?? false}
                documents={metadata?.internalDocuments}
              />
            )}
          </div>
        </header>

        {!activeSession || activeSession.messages.length === 0 ? (
          <>
            <section className="workspace home-workspace">
              <h1 className="home-title">Bạn muốn hỏi gì về pháp luật?</h1>
              <p className="home-subtitle">Câu trả lời rõ ràng, căn cứ minh bạch.</p>
              <div className="composer-wrap">
                <Composer
                  value={input}
                  onChange={setInput}
                  onSend={() => void sendQuestion()}
                  onAbort={handleAbort}
                  loading={activeLoading}
                  stopping={activeStopping}
                />
              </div>
              <div className="sample-heading">Gợi ý câu hỏi</div>
              <div className="sample-grid">
                {sampleQuestions.slice(0, 3).map((item) => (
                  <button className="sample-card" type="button" key={item.label} onClick={() => void sendQuestion(item.question)}>
                    <span>{item.question}</span><ArrowUpRight size={16} strokeWidth={1.5} aria-hidden="true" />
                  </button>
                ))}
              </div>
            </section>
            <footer className="footer">LexAsk hỗ trợ tra cứu, không thay thế tư vấn pháp lý chính thức.</footer>
          </>
        ) : (
          <>
            <section className="workspace chat-workspace" ref={chatScrollRef}>
              <div className="chat-content">
                {activeSession.messages.map((message) => {
                  if (message.role === 'user') {
                    return (
                      <div className="user-row" key={message.id}>
                        <div className="user-bubble">{message.content}</div>
                      </div>
                    )
                  }
                  const primaryEvidences = (message.evidences ?? []).filter((e) => e.type === 'primary')
                  const contextEvidences = (message.evidences ?? []).filter((e) => e.type === 'context')

                  return (
                    <div className="answer-wrap" key={message.id}>
                      <img className="agent-mark-image" src={theme === 'dark' ? brandMarkDark : brandMarkLight} alt="" />
                      <div className="answer-column">
                        

                        {message.verificationBanner && (
                          <div className="verification-banner">
                            <strong>⚠ {message.verificationBanner.title}</strong>
                            {message.verificationBanner.message}
                          </div>
                        )}

                        {visibleAnswerContent(message).trim() && !(message.clarification?.status === 'pending' && message.clarification.questions.some(q => q.question.trim() === message.content.trim())) && (
                          <article className="answer-card answer-card--spaced">
                            <ReactMarkdown>
                              {preprocessMarkdown(visibleAnswerContent(message))}
                            </ReactMarkdown>
                          </article>
                        )}

                        {message.clarification && message.clarification.status === 'pending' && (
                          <ClarificationWizard
                            key={`${message.id}::${message.clarification.questions.map((q) => q.id).join(',')}`}
                            message={message}
                            onConfirm={(msg, payload, summary) => void confirmClarification(msg, payload, summary)}
                            disabled={activeLoading}
                          />
                        )}

                        {message.clarification?.status === 'completed' && message.clarification.completedSummary && (
                          <details className="clarification-card"><summary className="clarification-summary">Đã gửi thông tin làm rõ</summary><div className="wizard-question">{message.clarification.completedSummary}</div></details>
                        )}

                        {(hasRealAnswer(message) || primaryEvidences.length > 0 || contextEvidences.length > 0 || !!message.webContext?.length) && (
                          <div className="answer-meta">
                            <div className="answer-actions">
                            {!!visibleAnswerContent(message).trim() && <>
                            <button className="action-button icon-action" type="button" onClick={() => void copyAnswer(message.id, visibleAnswerContent(message))} aria-label="Sao chép câu trả lời" title="Sao chép câu trả lời">
                              {copiedId === message.id ? <span className="copy-feedback">✓</span> : <Copy size={16} aria-hidden="true" />}
                            </button>
                            <button className="action-button icon-action" type="button" onClick={() => void exportAnswer({ ...message, content: visibleAnswerContent(message) })} aria-label="Xuất văn bản Word" title="Xuất văn bản Word">
                              <Download size={16} aria-hidden="true" />
                            </button>
                            </>}
                            </div>
                            <div className="evidence-count">
                              {!!message.evidences?.length && <button type="button" className="source-count" onClick={() => openEvidence(message, message.evidences![0])}>{message.evidences.length} căn cứ</button>}
                              {!!message.webContext?.length && <button type="button" className="source-count" onClick={() => { setDrawerMessage(message); setDrawerKind('web'); setSelectedCitation(null) }}><SourceCluster items={message.webContext}/>{message.webContext.length} nguồn Web</button>}
                            </div>
                          </div>
                        )}
                      </div>
                    </div>
                  )
                })}

                {(activeLoading || activeStopped) && <div className="answer-wrap status-answer" role="status">
                  <img className="agent-mark-image" src={theme === 'dark' ? brandMarkDark : brandMarkLight} alt="" />
                  <div className="answer-column">
                  {activeLoading ? <div className="loading-answer"><span>{activeStopping ? 'Đang dừng…' : 'Đang xử lý yêu cầu…'}</span></div> : <div className="stopped-answer"><p>Đã dừng tạo câu trả lời.</p><button type="button" onClick={retryInterrupted}>Thử lại</button></div>}
                  </div>
                </div>}
              </div>
            </section>
            <div className="chat-composer-row">
              <Composer
                compact
                value={input}
                onChange={setInput}
                onSend={() => void sendQuestion()}
                onAbort={handleAbort}
                loading={activeLoading}
                stopping={activeStopping}
              />
              <footer className="footer">LexAsk hỗ trợ tra cứu, không thay thế tư vấn pháp lý chính thức.</footer>
            </div>
          </>
        )}
      </main>

      {drawerKind && drawerMessage && (
        <aside className={`citation-drawer ${drawerKind === 'web' ? 'web-drawer' : 'legal-drawer'}`} aria-label={drawerKind === 'legal' ? 'Căn cứ pháp lý' : 'Nguồn tham khảo Web'}>
          <div className="drawer-header"><h2>{drawerKind === 'legal' ? 'Căn cứ pháp lý' : 'Nguồn tham khảo Web'}</h2><button type="button" onClick={closeDrawer} aria-label="Đóng ngăn kéo"><X size={18}/></button></div>
          {drawerKind === 'legal' && selectedCitation ? <div className={`legal-split ${originalCollapsed ? 'original-collapsed' : ''}`}>
            <div className="related-excerpts"><div className="drawer-label">ĐOẠN TRÍCH LIÊN QUAN</div>
              {(['primary', 'context'] as const).map((kind) => {
                const items = (drawerMessage.evidences ?? []).filter(e => e.type === kind)
                if (!items.length) return null
                return <section key={kind}><h3>{kind === 'primary' ? 'Căn cứ chính' : 'Căn cứ liên quan'}</h3>{items.map(e => <button key={e.id} type="button" className={`excerpt-choice ${selectedCitation.id === e.id || selectedCitation.evidence_id === e.id ? 'selected' : ''}`} onClick={() => { setOriginalCollapsed(false); openEvidence(drawerMessage, e); originalRef.current?.scrollTo({ top: 0 }) }}><strong>{e.title}</strong><span>{e.excerpt || e.citation}</span></button>)}</section>
              })}
            </div>
            <div className="original-pane" ref={originalRef}><button className="original-toggle" type="button" aria-expanded={!originalCollapsed} onClick={() => setOriginalCollapsed(v => !v)}>TRÍCH ĐOẠN VĂN BẢN {originalCollapsed ? '▴' : '▾'}</button>{!originalCollapsed && <><CitationDrawerContent citation={selectedCitation} isContextType={selectedCitationIsContext} copiedCitation={copiedCitation} onCopy={(text) => void copyCitationText(text)}/><p className="original-note">Hệ thống hiện chỉ cung cấp đoạn trích và thông tin nguồn, chưa có toàn văn để đối chiếu trong ngăn này.</p></>}</div>
          </div> : <WebDrawer items={drawerMessage.webContext ?? []}/>}
        </aside>
      )}
    </div>
  )
}

export default App