/** @type {import('tailwindcss').Config} */
const config = {
  darkMode: "class",
  content: ["./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        terminal: {
          bg: "#0F172A",
          card: "#111827",
          muted: "#1E293B",
          border: "#334155",
          fg: "#F8FAFC",
          fgMuted: "#CBD5E1",
          primary: "#1E40AF",
          secondary: "#3B82F6",
          accent: "#D97706",
          positive: "#16A34A",
          negative: "#DC2626",
        },
      },
      fontFamily: {
        sans: ["var(--font-fira-sans)", "system-ui", "sans-serif"],
        mono: ["var(--font-fira-code)", "ui-monospace", "monospace"],
      },
    },
  },
  plugins: [],
};

export default config;
