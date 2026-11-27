/** Site credits shown in the footer and on the sign-in screen. Edit here to change them. */
export const AUTHOR = {
  name: "Aariz Khan",
  linkedin: "https://www.linkedin.com/in/aariz-khan--/",
};

export const GUIDE = {
  name: "Dr Shobha Bhatt",
  linkedin: "https://www.linkedin.com/in/shobha-bhatt-201113139/",
};

function LinkedInIcon() {
  return (
    <svg viewBox="0 0 24 24" width="14" height="14" aria-hidden="true" focusable="false">
      <path
        fill="currentColor"
        d="M20.45 20.45h-3.56v-5.57c0-1.33-.02-3.04-1.85-3.04-1.85 0-2.14 1.45-2.14 2.94v5.67H9.34V9h3.42v1.56h.05c.48-.9 1.64-1.85 3.37-1.85 3.6 0 4.27 2.37 4.27 5.46v6.28zM5.34 7.43a2.06 2.06 0 1 1 0-4.13 2.06 2.06 0 0 1 0 4.13zM7.12 20.45H3.56V9h3.56v11.45zM22.22 0H1.77C.79 0 0 .77 0 1.73v20.54C0 23.23.79 24 1.77 24h20.45c.98 0 1.78-.77 1.78-1.73V1.73C24 .77 23.2 0 22.22 0z"
      />
    </svg>
  );
}

function Person({ label, person }: { label: string; person: { name: string; linkedin: string } }) {
  return (
    <span className="credit-item">
      <span>{label}</span>
      <a href={person.linkedin} target="_blank" rel="noopener noreferrer" title={`${person.name} on LinkedIn`}>
        <span>{person.name}</span>
        <LinkedInIcon />
      </a>
    </span>
  );
}

export function Credit() {
  return (
    <span className="credit">
      <Person label="Built by" person={AUTHOR} />
      <span className="credit-sep" aria-hidden="true">·</span>
      <Person label="under the guidance of" person={GUIDE} />
    </span>
  );
}

export function SiteFooter() {
  return (
    <footer className="site-footer">
      <Credit />
      <span className="footer-links">
        <a href="/privacy">Privacy</a>
        <a href="/terms">Terms</a>
      </span>
    </footer>
  );
}
