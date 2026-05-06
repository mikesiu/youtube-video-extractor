export default function Home() {
  return (
    <main className="mx-auto max-w-2xl px-4 py-16">
      <div className="rounded-lg border border-zinc-200 bg-zinc-50 p-6">
        <h1 className="text-xl font-semibold text-zinc-900">
          Pipeline Rebuild In Progress
        </h1>
        <p className="mt-2 text-sm text-zinc-600">
          Milestone 0 removed the legacy extraction UI. Milestone 1 will add the
          new staged transcript pipeline and endpoints.
        </p>
      </div>
    </main>
  );
}
