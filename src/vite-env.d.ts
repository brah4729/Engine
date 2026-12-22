/// <reference types="vite/client" />

declare module '*.vue' {
  import type { DefineComponent } from 'vue'
  const component: DefineComponent<Record<string, unknown>, Record<string, unknown>, unknown>
  export default component
}

interface Window {
  /** Injected by the Tauri host; absent when the app runs in a plain browser. */
  __TAURI_INTERNALS__?: unknown
}
