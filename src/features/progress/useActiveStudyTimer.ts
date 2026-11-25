import { useEffect, useRef } from 'react';
import { progressRepo } from '../../storage/progressRepository';

const INACTIVITY_LIMIT_MS = 120_000;
const TICK_SECONDS = 15;

export function useActiveStudyTimer(lessonId: string | undefined): void {
  const lastActivityRef = useRef<number>(Date.now());

  useEffect(() => {
    if (!lessonId) return;

    const markActive = () => {
      lastActivityRef.current = Date.now();
    };

    const events: (keyof WindowEventMap)[] = ['mousemove', 'keydown', 'scroll', 'click', 'touchstart'];
    for (const ev of events) {
      window.addEventListener(ev, markActive, { passive: true });
    }

    const interval = window.setInterval(() => {
      if (document.visibilityState !== 'visible') return;
      if (Date.now() - lastActivityRef.current > INACTIVITY_LIMIT_MS) return;
      void progressRepo.addActiveStudySeconds(lessonId, TICK_SECONDS);
    }, TICK_SECONDS * 1000);

    return () => {
      window.clearInterval(interval);
      for (const ev of events) {
        window.removeEventListener(ev, markActive);
      }
    };
  }, [lessonId]);
}
