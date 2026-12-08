(function () {
  // Toast helper
  const toastEl = document.getElementById('toast');
  let toastTimer = null;
  function showToast(msg) {
    if (!toastEl) return;
    toastEl.textContent = msg;
    toastEl.classList.add('show');
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => toastEl.classList.remove('show'), 2600);
  }

  // arXiv placeholder handler
  const arxivLink = document.getElementById('arxiv-link');
  if (arxivLink) {
    arxivLink.addEventListener('click', (e) => {
      const href = arxivLink.getAttribute('href');
      if (!href || href === '#') {
        e.preventDefault();
        showToast('arXiv preprint link will be added once uploaded.');
      }
    });
  }

  // Demo video chapter buttons
  const demoVideo = document.getElementById('demo-video-player');
  const chapterBtns = document.querySelectorAll('.chapter-btn');
  if (demoVideo && chapterBtns.length) {
    chapterBtns.forEach((btn) => {
      btn.addEventListener('click', () => {
        const t = parseFloat(btn.dataset.time || '0');
        demoVideo.currentTime = t;
        demoVideo.play().catch(() => {});
        chapterBtns.forEach((b) => b.classList.remove('active'));
        btn.classList.add('active');
      });
    });

    demoVideo.addEventListener('timeupdate', () => {
      const cur = demoVideo.currentTime;
      let activeIdx = 0;
      chapterBtns.forEach((btn, idx) => {
        if (cur >= parseFloat(btn.dataset.time || '0') - 0.3) activeIdx = idx;
      });
      chapterBtns.forEach((btn, idx) => btn.classList.toggle('active', idx === activeIdx));
    });
  }

  // Generic Tab Switcher
  document.querySelectorAll('[data-tab-group]').forEach((group) => {
    const buttons = group.querySelectorAll('.tab-btn');
    const groupName = group.dataset.tabGroup;
    const panels = document.querySelectorAll(`[data-tab-panel="${groupName}"]`);
    buttons.forEach((btn) => {
      btn.addEventListener('click', () => {
        const target = btn.dataset.tab;
        buttons.forEach((b) => b.classList.toggle('active', b === btn));
        panels.forEach((p) => {
          const isTarget = p.dataset.tabId === target;
          p.classList.toggle('active', isTarget);
          p.querySelectorAll('video').forEach((v) => {
            if (isTarget) {
              v.play().catch(() => {});
            } else {
              v.pause();
            }
          });
        });
      });
    });
  });

  // 4x4 Motion Type x Transfer Direction Dual Filter
  const motionChips = document.querySelectorAll('[data-filter-motion]');
  const dirChips = document.querySelectorAll('[data-filter-dir]');
  const galleryCards = document.querySelectorAll('.gallery-card');
  const countEl = document.getElementById('gallery-count');
  const resetBtn = document.getElementById('gallery-reset');

  let activeMotion = 'all';
  let activeDir = 'all';

  function updateGallery() {
    let visible = 0;
    galleryCards.forEach((card) => {
      const matchM = activeMotion === 'all' || card.dataset.motion === activeMotion;
      const matchD = activeDir === 'all' || card.dataset.dir === activeDir;
      const show = matchM && matchD;
      card.classList.toggle('hidden', !show);
      const vid = card.querySelector('video');
      if (vid) {
        if (show) {
          vid.play().catch(() => {});
        } else {
          vid.pause();
        }
      }
      if (show) visible += 1;
    });
    if (countEl) {
      countEl.textContent = `Showing ${visible} of ${galleryCards.length} starred examples`;
    }
  }

  motionChips.forEach((chip) => {
    chip.addEventListener('click', () => {
      activeMotion = chip.dataset.filterMotion;
      motionChips.forEach((c) => c.classList.toggle('active', c === chip));
      updateGallery();
    });
  });

  dirChips.forEach((chip) => {
    chip.addEventListener('click', () => {
      activeDir = chip.dataset.filterDir;
      dirChips.forEach((c) => c.classList.toggle('active', c === chip));
      updateGallery();
    });
  });

  if (resetBtn) {
    resetBtn.addEventListener('click', () => {
      activeMotion = 'all';
      activeDir = 'all';
      motionChips.forEach((c) => c.classList.toggle('active', c.dataset.filterMotion === 'all'));
      dirChips.forEach((c) => c.classList.toggle('active', c.dataset.filterDir === 'all'));
      updateGallery();
    });
  }

  // Independent Control 4-grid selector
  const indepBtns = document.querySelectorAll('[data-indep-src]');
  const indepVideo = document.getElementById('indep-video');
  const indepCaption = document.getElementById('indep-caption');
  if (indepVideo && indepBtns.length) {
    indepBtns.forEach((btn) => {
      btn.addEventListener('click', () => {
        indepBtns.forEach((b) => b.classList.remove('active'));
        btn.classList.add('active');
        indepVideo.src = btn.dataset.indepSrc;
        indepVideo.load();
        indepVideo.play().catch(() => {});
        if (indepCaption) indepCaption.textContent = btn.dataset.indepCaption || '';
      });
    });
  }

  // Lazy autoplay only visible looping videos (keeps GPU/CPU smooth)
  const autoVideos = document.querySelectorAll('video[data-autoplay]');
  if ('IntersectionObserver' in window && autoVideos.length) {
    const io = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          const v = entry.target;
          const card = v.closest('.hidden, .tab-panel:not(.active)');
          if (entry.isIntersecting && !card) {
            v.play().catch(() => {});
          } else {
            v.pause();
          }
        });
      },
      { threshold: 0.15 }
    );
    autoVideos.forEach((v) => io.observe(v));
  }

  // Lightbox for architecture diagram
  const lightbox = document.getElementById('lightbox');
  const lightboxImg = document.getElementById('lightbox-img');
  document.querySelectorAll('[data-zoomable]').forEach((img) => {
    img.addEventListener('click', () => {
      if (!lightbox || !lightboxImg) return;
      lightboxImg.src = img.src;
      lightboxImg.alt = img.alt;
      lightbox.classList.add('open');
    });
  });
  if (lightbox) {
    lightbox.addEventListener('click', () => lightbox.classList.remove('open'));
    document.addEventListener('keydown', (e) => {
      if (e.key === 'Escape') lightbox.classList.remove('open');
    });
  }

  // Copy BibTeX
  const copyBtn = document.getElementById('copy-bibtex');
  const bibEl = document.getElementById('bibtex-code');
  if (copyBtn && bibEl) {
    copyBtn.addEventListener('click', () => {
      const text = bibEl.innerText.trim();
      navigator.clipboard
        .writeText(text)
        .then(() => {
          copyBtn.textContent = 'Copied!';
          showToast('BibTeX copied to clipboard.');
          setTimeout(() => (copyBtn.textContent = 'Copy'), 1800);
        })
        .catch(() => showToast('Select and copy BibTeX manually.'));
    });
  }
})();
