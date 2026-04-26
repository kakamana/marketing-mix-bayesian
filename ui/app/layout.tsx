import "./globals.css";

export const metadata = {
  title: "Marketing Mix Modeling — Bayesian",
  description: "Adstock + Hill saturation + budget reallocation",
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
