import React, { useState } from 'react';
import { 
  User, 
  Bot, 
  Copy, 
  Check, 
  Layers, 
  Clock, 
  Volume2, 
  VolumeX,
  FileCheck,
  Sparkles,
  ExternalLink
} from 'lucide-react';
import { voiceEngine } from '../services/voice';
import MarkdownText from './MarkdownText';

export default function MessageItem({ message, onOpenCitations }) {
  const [copied, setCopied] = useState(false);
  const isUser = message.role === 'user';
  const hasSources = message.sources && message.sources.length > 0;
  const [isSpeakingThis, setIsSpeakingThis] = useState(false);

  const handleCopy = () => {
    if (message?.content) {
      navigator.clipboard.writeText(message.content);
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    }
  };

  const handleToggleSpeak = () => {
    if (isSpeakingThis) {
      voiceEngine.stopSpeaking();
      setIsSpeakingThis(false);
    } else {
      voiceEngine.speakText(message.content, () => {
        setIsSpeakingThis(false);
      });
      setIsSpeakingThis(true);
    }
  };

  return (
    <div className={`flex w-full ${isUser ? 'justify-end' : 'justify-start'} animate-fade-in-up group`}>
      <div className={`flex max-w-2xl lg:max-w-3xl space-x-3 ${isUser ? 'flex-row-reverse space-x-reverse' : 'flex-row'}`}>
        
        {/* Avatar Badge */}
        <div className="shrink-0 mt-0.5">
          {isUser ? (
            <div className="w-8 h-8 rounded-xl bg-slate-900 text-white flex items-center justify-center shadow-sm font-semibold text-xs">
              <User className="w-4 h-4" />
            </div>
          ) : (
            <div className="w-8 h-8 rounded-xl bg-gradient-to-br from-indigo-600 via-violet-600 to-fuchsia-500 text-white flex items-center justify-center shadow-sm">
              <Bot className="w-4 h-4" />
            </div>
          )}
        </div>

        {/* Message Content Bubble */}
        <div className="flex flex-col space-y-1.5 min-w-0">
          
          {/* Metadata Row */}
          <div className={`flex items-center space-x-2 text-[11px] ${isUser ? 'justify-end text-slate-500' : 'text-slate-500'}`}>
            <span className="font-bold text-slate-700">
              {isUser ? 'You' : 'DocuMind Verified AI'}
            </span>
            {message.timestamp && <span>{message.timestamp}</span>}
            {/* Latency badge removed (18 Dec 2026): "6.819s latency"
                on every answer looked broken in Saad's demo video.
                Timing stays available internally via citations. */}
          </div>

          {/* Main Bubble Card */}
          <div
            className={`p-4 sm:p-5 rounded-2xl text-xs sm:text-sm leading-relaxed ${
              isUser
                ? 'bg-slate-900 text-white shadow-sm rounded-tr-sm'
                : 'bg-white text-slate-800 border border-slate-200/80 shadow-sm rounded-tl-sm'
            }`}
          >
            {/* Answer Text */}
            <div className="break-words max-w-none text-xs sm:text-sm">
              {message.content ? (
                <>
                  {isUser ? (
                    <span className="whitespace-pre-wrap">{message.content}</span>
                  ) : (
                    <MarkdownText text={message.content} />
                  )}
                  {message.isStreaming && (
                    <span
                      aria-hidden="true"
                      className="inline-block w-2 h-4 ml-0.5 align-text-bottom bg-violet-600 animate-pulse"
                    />
                  )}
                </>
              ) : message.isStreaming ? (
                <div className="flex items-center space-x-2 py-1 text-slate-400 text-xs" aria-live="polite">
                  <span className="flex space-x-1" aria-hidden="true">
                    <span className="w-1.5 h-1.5 rounded-full bg-indigo-600 animate-bounce" />
                    <span className="w-1.5 h-1.5 rounded-full bg-violet-600 animate-bounce [animation-delay:150ms]" />
                    <span className="w-1.5 h-1.5 rounded-full bg-fuchsia-500 animate-bounce [animation-delay:300ms]" />
                  </span>
                  <span className="font-medium text-slate-500">
                    {message.status === 'retrieving'
                      ? message.statusText || 'Retrieving relevant chunks from your document…'
                      : message.status === 'agent'
                        ? message.statusText || 'Agent is working — routing, running the specialist, fact-checking…'
                        : 'Generating answer…'}
                  </span>
                </div>
              ) : (
                <span className="text-slate-500 italic">No content</span>
              )}
            </div>

            {/* Agent step timeline + fact-check verdict (Phase 4).
                Shown on assistant messages that came from Agent mode. */}
            {!isUser && message.agentSteps && message.agentSteps.length > 0 && (
              <div className="mt-3 rounded-xl bg-slate-50 border border-slate-100 p-3">
                <p className="text-[10px] font-bold uppercase tracking-wider text-slate-500 mb-1.5">
                  Agent steps{message.intent ? ` · ${message.intent}` : ''}
                  {message.cached && (
                    <span className="ml-2 normal-case tracking-normal px-1.5 py-0.5 rounded-md bg-emerald-100 text-emerald-700 font-semibold">
                      Cached — no LLM call
                    </span>
                  )}
                </p>
                <ul className="space-y-1">
                  {message.agentSteps.map((step, i) => (
                    <li key={i} className="flex items-start gap-1.5 text-[11px] text-slate-600 leading-relaxed">
                      <span className="w-1.5 h-1.5 rounded-full bg-indigo-500 mt-1 shrink-0" />
                      <span>
                        <span className="font-semibold text-slate-700">{step.node}: </span>
                        {step.message}
                      </span>
                    </li>
                  ))}
                </ul>
                {message.verification && (
                  <p className={`mt-2 text-[11px] font-semibold ${
                    message.verification.status === 'passed'
                      ? 'text-emerald-700'
                      : 'text-amber-700'
                  }`}>
                    Fact-check: {message.verification.status}
                    {typeof message.verification.checked === 'number' && message.verification.checked > 0
                      ? ` — ${message.verification.supported}/${message.verification.checked} claims supported`
                      : ''}
                    {message.verification.removed > 0
                      ? `, ${message.verification.removed} unsupported claim(s) removed`
                      : ''}
                  </p>
                )}
              </div>
            )}

            {/* Citations Pill for AI Answers + message actions.
                Copy / read-aloud are available on every assistant message,
                not only on ones that happened to return sources. */}
            {!isUser && (hasSources || message.content) && (
              <div className="mt-3.5 pt-3 border-t border-slate-100 flex items-center justify-between">
                {hasSources ? (
                  <button
                    type="button"
                    onClick={() => onOpenCitations(message.sources, message.retrievalTime)}
                    className="inline-flex items-center space-x-1.5 px-3 py-1.5 rounded-lg bg-emerald-50 hover:bg-emerald-100 text-emerald-800 border border-emerald-200 text-xs font-semibold transition-all shadow-sm group focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-emerald-500"
                  >
                    <FileCheck className="w-3.5 h-3.5 text-emerald-600 group-hover:scale-110 transition-transform" />
                    <span>Inspect {message.sources.length} Verified Sources</span>
                    <ExternalLink className="w-3 h-3 text-emerald-600 opacity-60 ml-0.5" />
                  </button>
                ) : (
                  <span />
                )}

                {/* Actions: Copy & Audio */}
                <div className="flex items-center space-x-1 text-slate-400">
                  <button
                    type="button"
                    onClick={handleToggleSpeak}
                    aria-label={isSpeakingThis ? 'Stop reading aloud' : 'Read response aloud'}
                    aria-pressed={isSpeakingThis}
                    className="p-2 rounded-lg hover:text-slate-700 hover:bg-slate-100 transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500"
                  >
                    {isSpeakingThis ? <VolumeX className="w-3.5 h-3.5 text-indigo-600" /> : <Volume2 className="w-3.5 h-3.5" />}
                  </button>
                  <button
                    type="button"
                    onClick={handleCopy}
                    aria-label={copied ? 'Response copied' : 'Copy response'}
                    className="p-2 rounded-lg hover:text-slate-700 hover:bg-slate-100 transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500"
                  >
                    {copied ? <Check className="w-3.5 h-3.5 text-emerald-600" /> : <Copy className="w-3.5 h-3.5" />}
                  </button>
                </div>
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
