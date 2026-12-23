import toothpick from "@/assets/toothpick.png"

/** Two strips of tape on vest fabric: the console's mark, drawn, not a glyph. */
export function Mark({ className }: { className?: string }) {
  // A vest panel crossed by one diagonal strip of reflective tape.
  return (
    <svg viewBox="0 0 24 24" className={className} aria-hidden>
      <defs>
        <clipPath id="mark-clip"><rect x="1" y="1" width="22" height="22" rx="5" /></clipPath>
      </defs>
      <g clipPath="url(#mark-clip)">
        <rect x="1" y="1" width="22" height="22" fill="var(--fluoro-ink)" />
        <g transform="rotate(-38 12 12)">
          <rect x="-6" y="8.6" width="36" height="1" fill="var(--fluoro)" />
          <rect x="-6" y="9.6" width="36" height="4.8" fill="var(--tape)" />
          <rect x="-6" y="14.4" width="36" height="1" fill="var(--fluoro)" />
        </g>
      </g>
    </svg>
  )
}
export function Wordmark() {
  return (
    <span className="flex items-center gap-2">
      <img src={toothpick} alt="" aria-hidden className="size-8 object-contain" />
      <span className="label hidden font-bold text-[17px] sm:inline tracking-[0.02em] uppercase leading-none text-fluoro-ink">Chachkalica</span>
    </span>
  )
}
