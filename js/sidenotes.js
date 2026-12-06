(() => {
    const article = document.querySelector('article.blog-post');
    if (!article) return;

    const notes = [
        ...article.querySelectorAll('.footnotes > ol > li')
    ];

    const refs = new Map();

    article.querySelectorAll('a.footnote[href^="#"]').forEach(ref => {
        if (ref.closest('.footnotes')) return;

        const id = ref.getAttribute('href').slice(1);
        if (!refs.has(id)) refs.set(id, ref);
    });

    if (!notes.length || notes.some(note => !refs.has(note.id)))
        return;

    const wide = window.matchMedia(
        'screen and (min-width: 1440px)'
    );

    function layout() {
        article.classList.toggle('sidenotes-active', wide.matches);
        article.style.removeProperty('--sidenote-padding');

        if (!wide.matches) return;

        const bounds = article.getBoundingClientRect();
        let bottom = -20;

        notes.forEach(note => {
            const ref = refs.get(note.id);
            const anchor = ref.getBoundingClientRect().top - bounds.top;

            // Prevent overlapping sidenotes.
            const top = Math.max(0, anchor, bottom + 20);

            note.style.top = `${top}px`;
            bottom = top + note.getBoundingClientRect().height;
        });

        // Prevent long sidenotes from overlapping the footer.
        const padding = Math.max(0, bottom + 20 - bounds.height);
        article.style.setProperty('--sidenote-padding', `${padding}px`);
    }

    let scheduled = false;

    function schedule() {
        if (scheduled) return;
        scheduled = true;

        requestAnimationFrame(() => {
            scheduled = false;
            layout();
        });
    }

    window.addEventListener('resize', schedule);
    window.addEventListener('load', schedule);

    if (document.fonts)
        document.fonts.ready.then(schedule);

    if ('ResizeObserver' in window) {
        const observer = new ResizeObserver(schedule);
        observer.observe(article);
        notes.forEach(note => observer.observe(note));
    }

    layout();
})();
