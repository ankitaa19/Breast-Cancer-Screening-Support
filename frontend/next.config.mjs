/** @type {import('next').NextConfig} */
const BACKEND = process.env.BACKEND_URL || "http://127.0.0.1:8000";
const nextConfig = {
  reactStrictMode: true,
  // Browser calls /api/... on port 3000; Next forwards them to the FastAPI service (no CORS needed).
  async rewrites() {
    return [{ source: "/api/:path*", destination: `${BACKEND}/api/:path*` }];
  },
};
export default nextConfig;
