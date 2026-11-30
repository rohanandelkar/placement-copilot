import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Placement Copilot",
  description: "Turn a job description into a clear, personalized preparation plan.",
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
