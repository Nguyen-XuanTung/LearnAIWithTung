import React from 'react';
import { HashRouter, Navigate, Route, Routes } from 'react-router-dom';
import { AppShell } from '../components/layout/AppShell';
import { DashboardPage } from '../features/curriculum/DashboardPage';
import { LessonReaderPage } from '../features/lesson-reader/LessonReaderPage';
import { BackupPage } from '../features/progress/BackupPage';
import { AssessmentsPage } from '../features/quizzes/AssessmentsPage';
import { AlgorithmsPage } from '../features/references/AlgorithmsPage';
import { FormulasPage } from '../features/references/FormulasPage';
import { GlossaryPage } from '../features/references/GlossaryPage';
import { ReviewAndBookmarksPage } from '../features/review/ReviewAndBookmarksPage';
import { SearchPage } from '../features/search/SearchPage';

export const App: React.FC = () => {
  return (
    <HashRouter>
      <AppShell>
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
      </AppShell>
    </HashRouter>
  );
};

export default App;
