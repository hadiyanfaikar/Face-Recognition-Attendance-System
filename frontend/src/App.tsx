import { useEffect, useState } from "react";
import { AppLayout } from "./layouts/AppLayout";
import { api } from "./services/api";
import type { PageKey, SystemStatus } from "./types";
import { DashboardPage } from "./pages/DashboardPage";
import { LiveRecognitionPage } from "./pages/LiveRecognitionPage";
import { UsersPage } from "./pages/UsersPage";
import { FaceRegistrationPage } from "./pages/FaceRegistrationPage";
import { AttendancePage } from "./pages/AttendancePage";
import { ReportsPage } from "./pages/ReportsPage";
import { SettingsPage } from "./pages/SettingsPage";

export function App() {
  const [activePage, setActivePage] = useState<PageKey>("dashboard");
  const [systemStatus, setSystemStatus] = useState<SystemStatus | null>(null);
  const [enrollUserId, setEnrollUserId] = useState<number | null>(null);

  const refreshStatus = async () => {
    try {
      const status = await api.getSystemStatus();
      setSystemStatus(status);
    } catch {
      // Backend might be restarting; keep last status
    }
  };

  useEffect(() => {
    refreshStatus();
    const timer = setInterval(refreshStatus, 4000);
    return () => clearInterval(timer);
  }, []);

  const handleEnrollUser = (userId: number) => {
    setEnrollUserId(userId);
    setActivePage("registration");
  };

  return (
    <AppLayout
      activePage={activePage}
      onNavigate={setActivePage}
      systemStatus={systemStatus}
    >
      {activePage === "dashboard" && <DashboardPage onNavigate={setActivePage} />}
      {activePage === "live" && (
        <LiveRecognitionPage
          systemStatus={systemStatus}
          onRefreshStatus={refreshStatus}
        />
      )}
      {activePage === "users" && <UsersPage onEnrollUser={handleEnrollUser} />}
      {activePage === "registration" && (
        <FaceRegistrationPage preselectedUserId={enrollUserId} />
      )}
      {activePage === "attendance" && <AttendancePage />}
      {activePage === "reports" && <ReportsPage />}
      {activePage === "settings" && <SettingsPage systemStatus={systemStatus} />}
    </AppLayout>
  );
}

export default App;
