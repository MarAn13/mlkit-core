document$.subscribe(function() {
  const yearEl = document.getElementById("copyright-year");
  const currentYear = new Date().getFullYear();

  if (yearEl && currentYear > 2026) {
    yearEl.textContent = `-${currentYear}`;
  }
});
