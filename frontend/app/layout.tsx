import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Placement Copilot — Career Intelligence Workspace",
  description: "Explainable job matching, skill-gap insights, and recruiter-ready interview preparation.",
  openGraph: {
    title: "Placement Copilot — Career Intelligence Workspace",
    description: "Turn a job posting into an explainable match report and focused interview plan.",
    type: "website",
  },
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
