interface NavBarProps {
  mode: "landing" | "result";
  onReset: () => void;
}

export function NavBar({ mode, onReset }: NavBarProps) {
  return (
    <header className="site-header">
      <div className="container-hero header-inner">
        <a
          href="/"
          className="wordmark"
          onClick={(e) => {
            e.preventDefault();
            onReset();
          }}
        >
          Zigard
        </a>

        {mode === "landing" ? (
          <nav className="nav-links" aria-label="Primary">
            <a href="#how-it-works" className="nav-link">
              How it works
            </a>
            <a href="#for-teams" className="nav-link">
              For teams
            </a>
          </nav>
        ) : (
          <nav className="nav-links" aria-label="Actions">
            <button type="button" className="nav-action-link" onClick={onReset}>
              Check another recording
            </button>
          </nav>
        )}
      </div>
    </header>
  );
}
