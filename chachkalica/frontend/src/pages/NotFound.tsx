import { Link } from "react-router"

export function NotFound() {
  return (
    <div className="max-w-lg py-16">
      <h1 className="label text-[26px] font-bold">This page isn’t in the console.</h1>
      <p className="mt-2 text-graphite-200">
        The link may be from an older build, or the page lives only in the classic admin for now.
      </p>
      <div className="mt-4 flex gap-4 text-[14px]">
        <Link to="/" className="text-fluoro underline underline-offset-4">Back to the overview</Link>
        <a href="/admin/" className="text-graphite-200 underline underline-offset-4">Open the classic admin</a>
      </div>
    </div>
  )
}
