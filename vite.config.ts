import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
import tailwindcss from '@tailwindcss/vite';

const isGitHubPages = process.env.GITHUB_PAGES === 'true';

export default defineConfig({
  base: isGitHubPages ? '/LearnAIWithTung/' : '/',
  plugins: [react(), tailwindcss()],
  server: {
    host: '127.0.0.1',
    port: 5700,
    strictPort: true,
  },
  preview: {
    host: '127.0.0.1',
    port: 5701,
    strictPort: true,
  },
  build: {
    // Measured 23/12/2026: every chunk loaded on first visit is under 300 kB. The one chunk above the
    // default 500 kB is the search index (628 kB, 232 kB gzip), loaded only when the learner searches.
    chunkSizeWarningLimit: 700,
    rollupOptions: {
      output: {
        // List react/jsx-runtime and react-dom/client with React: left out, Rollup put the JSX runtime
        // into the markdown chunk, so every page also downloaded KaTeX. The lesson list gets its own
        // chunk, so a content change does not invalidate the cached app code.
        manualChunks(id) {
          const path = id.replace(/\\/g, '/');
          if (path.endsWith('/src/generated/curriculum-manifest.json')) return 'curriculum';
          const pkg = /\/node_modules\/((?:@[^/]+\/)?[^/]+)\//.exec(path)?.[1];
          if (!pkg) return undefined;
          if (['react', 'react-dom', 'react-router', 'react-router-dom', 'scheduler'].includes(pkg)) return 'vendor';
          if (['react-markdown', 'remark-gfm', 'remark-math', 'rehype-katex', 'katex'].includes(pkg)) return 'markdown';
          if (['dexie', 'dexie-react-hooks'].includes(pkg)) return 'storage';
          return undefined;
        },
      },
    },
  },
});
