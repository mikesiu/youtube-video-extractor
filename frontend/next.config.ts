import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  // Avoids dev-only RSC manifest / SegmentViewNode errors and stale chunk refs
  // after hot reload (see Next 15 devtools segment explorer).
  experimental: {
    devtoolSegmentExplorer: false,
  },
};

export default nextConfig;
