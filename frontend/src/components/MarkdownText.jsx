import React from 'react';

/**
 * Minimal, safe markdown renderer for agent answers (18 Dec 2026).
 * Answers used to render as raw text, so employers saw literal
 * "**AI Automation**" and "[Chunk 3]" in the demo recording.
 * Supports: # headings, - / * bullets, 1. numbered lists,
 * **bold**, `code`, and strips internal [Chunk N] citation markers
 * (real citations live in the "Verified Sources" drawer).
 * No HTML injection: everything renders as React text nodes.
 */
export function cleanAnswerText(text) {
  return String(text || '')
    .replace(/\s*\[Chunk\s*\d+\]/gi, '')
    .replace(/\s*\[Source\s*\d+\]/gi, '');
}

function renderInline(text, keyPrefix) {
  const parts = [];
  const pattern = /(\*\*[^*]+\*\*|`[^`]+`)/g;
  let last = 0;
  let match;
  let i = 0;
  while ((match = pattern.exec(text)) !== null) {
    if (match.index > last) parts.push(text.slice(last, match.index));
    const token = match[0];
    if (token.startsWith('**')) {
      parts.push(
        <strong key={`${keyPrefix}-${i}`} className="font-bold text-slate-900">
          {token.slice(2, -2)}
        </strong>
      );
    } else {
      parts.push(
        <code
          key={`${keyPrefix}-${i}`}
          className="px-1 py-0.5 rounded bg-slate-100 text-[0.85em] font-mono"
        >
          {token.slice(1, -1)}
        </code>
      );
    }
    last = match.index + token.length;
    i += 1;
  }
  if (last < text.length) parts.push(text.slice(last));
  return parts;
}

export default function MarkdownText({ text }) {
  const lines = cleanAnswerText(text).split('\n');
  const blocks = [];
  let list = null;

  const flushList = () => {
    if (list) {
      const items = list.items;
      const ordered = list.ordered;
      const Tag = ordered ? 'ol' : 'ul';
      blocks.push(
        <Tag
          key={`list-${blocks.length}`}
          className={`${ordered ? 'list-decimal' : 'list-disc'} pl-5 space-y-1 my-1.5`}
        >
          {items.map((item, i) => (
            <li key={i}>{renderInline(item, `li-${blocks.length}-${i}`)}</li>
          ))}
        </Tag>
      );
      list = null;
    }
  };

  lines.forEach((raw, idx) => {
    const line = raw.trim();
    if (!line) {
      flushList();
      return;
    }
    const heading = line.match(/^#{1,4}\s+(.*)$/);
    if (heading) {
      flushList();
      blocks.push(
        <p key={idx} className="font-bold text-slate-900 mt-2.5 mb-1 first:mt-0">
          {renderInline(heading[1], `h-${idx}`)}
        </p>
      );
      return;
    }
    const bullet = line.match(/^[-*•]\s+(.*)$/);
    const numbered = line.match(/^\d+[.)]\s+(.*)$/);
    if (bullet || numbered) {
      const ordered = Boolean(numbered);
      if (!list || list.ordered !== ordered) {
        flushList();
        list = { ordered, items: [] };
      }
      list.items.push((bullet || numbered)[1]);
      return;
    }
    flushList();
    blocks.push(
      <p key={idx} className="my-1 first:mt-0 last:mb-0">
        {renderInline(line, `p-${idx}`)}
      </p>
    );
  });
  flushList();

  return <div className="break-words">{blocks}</div>;
}
