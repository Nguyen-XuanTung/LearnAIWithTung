import React, { Suspense, lazy } from 'react';
import { HashRouter, Navigate, Route, Routes } from 'react-router-dom';
import { AppShell } from '../components/layout/AppShell';
import { HomePage } from '../features/curriculum/HomePage';

const CoursePage = lazy(() =>
  import('../features/curriculum/CoursePage').then((m) => ({ default: m.CoursePage })),
);
const LessonReaderPage = lazy(() =>
  import('../features/lesson-reader/LessonReaderPage').then((m) => ({ default: m.LessonReaderPage })),
);
const LibrariesPage = lazy(() =>
  import('../features/hubs/LibrariesPage').then((m) => ({ default: m.LibrariesPage })),
);
const ModelSelectorPage = lazy(() =>
  import('../features/hubs/ModelSelectorPage').then((m) => ({ default: m.ModelSelectorPage })),
);
const CodeReadingLabPage = lazy(() =>
  import('../features/hubs/CodeReadingLabPage').then((m) => ({ default: m.CodeReadingLabPage })),
);
const DebuggingLabPage = lazy(() =>
  import('../features/hubs/DebuggingLabPage').then((m) => ({ default: m.DebuggingLabPage })),
);
const ProjectsPage = lazy(() =>
  import('../features/hubs/ProjectsPage').then((m) => ({ default: m.ProjectsPage })),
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
const PlaygroundPage = lazy(() =>
  import('../features/playground/PlaygroundPage').then((m) => ({ default: m.PlaygroundPage })),
);
const LabPage = lazy(() => import('../features/lab/LabPage').then((m) => ({ default: m.LabPage })));
const SearchPage = lazy(() =>
  import('../features/search/SearchPage').then((m) => ({ default: m.SearchPage })),
);

export const App: React.FC = () => {
  return (
    <HashRouter>
      <AppShell>
        <Suspense
          fallback={
            <div className="py-16 text-center text-sm text-[var(--text-muted)]">Đang tải...</div>
          }
        >
          <Routes>
            <Route path="/" element={<HomePage />} />
            <Route path="/course/:courseId" element={<CoursePage />} />
            <Route path="/lesson/:lessonId" element={<LessonReaderPage />} />
            <Route path="/libraries" element={<LibrariesPage />} />
            <Route path="/model-selector" element={<ModelSelectorPage />} />
            <Route path="/code-reading" element={<CodeReadingLabPage />} />
            <Route path="/debugging" element={<DebuggingLabPage />} />
            <Route path="/projects" element={<ProjectsPage />} />
            <Route path="/search" element={<SearchPage />} />
            <Route path="/playground" element={<PlaygroundPage />} />
            <Route path="/lab" element={<LabPage />} />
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
