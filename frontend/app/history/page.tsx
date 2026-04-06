import Link from "next/link";

// Scaffold page — no data fetching yet.
// The backend does not yet expose a job history endpoint.
// This page will be implemented in Phase 10.

export default function HistoryPage() {
  return (
    <div className="mx-auto max-w-2xl px-4 py-10">
      <h1 className="text-2xl font-bold text-zinc-900">Job History</h1>
      <p className="mt-3 text-sm text-zinc-500">
        Recent extraction jobs will appear here once the history endpoint is
        available.
      </p>
      <Link
        href="/"
        className="mt-6 inline-block text-sm font-medium text-blue-600 underline hover:text-blue-800"
      >
        ← Back to extractor
      </Link>
    </div>
  );
}
