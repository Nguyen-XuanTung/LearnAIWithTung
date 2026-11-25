import React, { Suspense, lazy } from 'react';
import { HashRouter, Navigate, Route, Routes } from 'react-router-dom';
import { AppShell } from '../components/layout/AppShell';
import { DashboardPage } from '../features/curriculum/DashboardPage';

const LessonReaderPage = lazy(() =>
  import('../features/lesson-reader/LessonReaderPage').then((m) => ({ default: m.LessonReaderPage })),
);
const BackupPage = lazy(() =>
  import('../features/progress/BackupPage').then((m) => ({ default: m.BackupPage })),
);
const AssessmentsPage = lazy(() =>
  import('../features/quizzes/AssessmentsPage').then((m) => ({ default: m.AssessmentsPage })),
);
const AlgorithmsPage = lazy(() =>
  import('../features/references/AlgorithmsPage').then((m) => ({ default: m.AlgorithmsPage })),
);
const FormulasPage = lazy(() =>
  import('../features/references/FormulasPage').then((m) => ({ default: m.FormulasPage })),
);
const GlossaryPage = lazy(() =>
  import('../features/references/GlossaryPage').then((m) => ({ default: m.GlossaryPage })),
);
const ReviewAndBookmarksPage = lazy(() =>
  import('../features/review/ReviewAndBookmarksPage').then((m) => ({
    default: m.ReviewAndBookmarksPage,
  })),
);
const SearchPage = lazy(() =>
  import('../features/search/SearchPage').then((m) => ({ default: m.SearchPage })),
);

export const App: React.FC = () => {
  return (
    <HashRouter>
      <AppShell>
        <Suspense
          fallback={
            <div className="py-12 text-center text-sm text-[var(--text-muted)]">
              Đang tải nội dung...
            </div>
          }
        >
          <Routes>
            <Route path="/" element={<DashboardPage />} />
            <Route path="/lesson/:lessonId" element={<LessonReaderPage />} />
            <Route path="/search" element={<SearchPage />} />
            <Route path="/glossary" element={<GlossaryPage />} />
            <Route path="/algorithms" element={<AlgorithmsPage />} />
            <Route path="/formulas" element={<FormulasPage />} />
            <Route path="/assessments" element={<AssessmentsPage />} />
            <Route path="/review" element={<ReviewAndBookmarksPage />} />
            <Route path="/backup" element={<BackupPage />} />
            <Route path="*" element={<Navigate to="/" replace />} />
          </Routes>
        </Suspense>
      </AppShell>
    </HashRouter>
  );
};

export default App;
