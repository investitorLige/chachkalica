import { StrictMode } from "react"
import { createRoot } from "react-dom/client"
import { createBrowserRouter, RouterProvider } from "react-router"
import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import "./index.css"
import { Layout } from "@/components/shell/Layout"
import { Overview } from "@/pages/Overview"
import { AreaIndex } from "@/pages/AreaIndex"
import { ResourceListPage } from "@/pages/ResourceListPage"
import { ResourceDetailPage } from "@/pages/ResourceDetailPage"
import { ResourceFormPage } from "@/pages/ResourceFormPage"
import { NotFound } from "@/pages/NotFound"
import { RouteError } from "@/pages/RouteError"
import { installChunkReload } from "@/lib/chunkReload"
import { lazy, Suspense } from "react"
import { TableSkeleton } from "@/components/data/ResourceTable"

const Drivers = lazy(() => import("@/pages/tags/Drivers").then((m) => ({ default: m.Drivers })))
const LabelPreview = lazy(() => import("@/pages/datasets/LabelPreview").then((m) => ({ default: m.LabelPreview })))
const Duplicates = lazy(() => import("@/pages/datasets/Duplicates").then((m) => ({ default: m.Duplicates })))
const DatasetAnalytics = lazy(() => import("@/pages/datasets/DatasetAnalytics").then((m) => ({ default: m.DatasetAnalytics })))
const VideoEvalAnalytics = lazy(() => import("@/pages/videos/VideoEvalAnalytics").then((m) => ({ default: m.VideoEvalAnalytics })))
const VideoEvalWatch = lazy(() => import("@/pages/videos/VideoEvalWatch").then((m) => ({ default: m.VideoEvalWatch })))
const DuplicatesReview = lazy(() => import("@/pages/datasets/DuplicatesReview").then((m) => ({ default: m.DuplicatesReview })))
const OverlapsReview = lazy(() => import("@/pages/datasets/OverlapsReview").then((m) => ({ default: m.OverlapsReview })))
const DatasetMerge = lazy(() => import("@/pages/datasets/Merge").then((m) => ({ default: m.Merge })))
const Consensus = lazy(() => import("@/pages/datasets/Consensus").then((m) => ({ default: m.Consensus })))
const LabelBackups = lazy(() => import("@/pages/datasets/LabelBackups").then((m) => ({ default: m.LabelBackups })))
const TrainingReport = lazy(() => import("@/pages/training/TrainingReport").then((m) => ({ default: m.TrainingReport })))
const CropReview = lazy(() => import("@/pages/training/CropReview").then((m) => ({ default: m.CropReview })))
const BestEpochStats = lazy(() => import("@/pages/training/BestEpochStats").then((m) => ({ default: m.BestEpochStats })))
const InferenceReport = lazy(() => import("@/pages/training/InferenceReport").then((m) => ({ default: m.InferenceReport })))
const VideoPlay = lazy(() => import("@/pages/media/Players").then((m) => ({ default: m.VideoPlay })))
const InferencePlay = lazy(() => import("@/pages/media/Players").then((m) => ({ default: m.InferencePlay })))
const VlmPlay = lazy(() => import("@/pages/media/Players").then((m) => ({ default: m.VlmPlay })))
const VideoSegments = lazy(() => import("@/pages/media/VideoSegments").then((m) => ({ default: m.VideoSegments })))
const VideoBoxes = lazy(() => import("@/pages/media/VideoBoxes").then((m) => ({ default: m.VideoBoxes })))
const ImageLabeller = lazy(() => import("@/pages/datasets/ImageLabeller").then((m) => ({ default: m.ImageLabeller })))
const CameraLive = lazy(() => import("@/pages/media/CameraLive").then((m) => ({ default: m.CameraLive })))
const VideoEvalCompare = lazy(() => import("@/pages/media/VideoEvalCompare").then((m) => ({ default: m.VideoEvalCompare })))
const BenchmarkReport = lazy(() => import("@/pages/reports/BenchmarkReport").then((m) => ({ default: m.BenchmarkReport })))
const BenchmarkCompare = lazy(() => import("@/pages/reports/BenchmarkCompare").then((m) => ({ default: m.BenchmarkCompare })))
const VlmRunReport = lazy(() => import("@/pages/reports/VlmRunReport").then((m) => ({ default: m.VlmRunReport })))
const VlmReview = lazy(() => import("@/pages/reports/VlmReview").then((m) => ({ default: m.VlmReview })))
const GenaugBuild = lazy(() => import("@/pages/reports/GenaugBuild").then((m) => ({ default: m.GenaugBuild })))
const SynthRun = lazy(() => import("@/pages/synth/SynthRun").then((m) => ({ default: m.SynthRun })))
const SynthGenerate = lazy(() => import("@/pages/synth/SynthGenerate").then((m) => ({ default: m.SynthGenerate })))
const SynthScore = lazy(() => import("@/pages/synth/SynthScore").then((m) => ({ default: m.SynthScore })))
const SynthJob = lazy(() => import("@/pages/synth/SynthJob").then((m) => ({ default: m.SynthJob })))
const ModelPreview = lazy(() => import("@/pages/evals/ModelPreview").then((m) => ({ default: m.ModelPreview })))
const HardImages = lazy(() => import("@/pages/evals/HardImages").then((m) => ({ default: m.HardImages })))
const EvalCompare = lazy(() => import("@/pages/evals/EvalCompare").then((m) => ({ default: m.EvalCompare })))
const HeadToHead = lazy(() => import("@/pages/evals/HeadToHead").then((m) => ({ default: m.HeadToHead })))
const TagAnalytics = lazy(() => import("@/pages/tags/TagAnalytics").then((m) => ({ default: m.TagAnalytics })))
const DataMachine = lazy(() => import("@/pages/settings/DataMachine").then((m) => ({ default: m.DataMachine })))
const Setup = lazy(() => import("@/pages/settings/DataMachine").then((m) => ({ default: m.Setup })))
import { TooltipProvider } from "@/components/ui/tooltip"
import { Toaster } from "@/components/ui/sonner"

const queryClient = new QueryClient({
  defaultOptions: { queries: { retry: 1, refetchOnWindowFocus: true, staleTime: 3_000 } },
})

installChunkReload()

const router = createBrowserRouter(
  [
    // Outside the shell: it must open with no account, no database and no data.
    { path: "setup", errorElement: <RouteError />, element: <Suspense fallback={<TableSkeleton />}><Setup /></Suspense> },
    {
      element: <Layout />,
      errorElement: <RouteError />,
      children: [
        { index: true, element: <Overview /> },
        { path: "drivers", element: <Suspense fallback={<TableSkeleton />}><Drivers /></Suspense> },
        { path: "tag-analytics", element: <Suspense fallback={<TableSkeleton />}><TagAnalytics /></Suspense> },
        { path: "datasets/labels/:pk", element: <Suspense fallback={<TableSkeleton />}><LabelPreview /></Suspense> },
        { path: "datasets/duplicates/:pk", element: <Suspense fallback={<TableSkeleton />}><Duplicates /></Suspense> },
        { path: "datasets/analytics", element: <Suspense fallback={<TableSkeleton />}><DatasetAnalytics /></Suspense> },
        { path: "datasets/duplicates-review", element: <Suspense fallback={<TableSkeleton />}><DuplicatesReview /></Suspense> },
        { path: "datasets/overlaps", element: <Suspense fallback={<TableSkeleton />}><OverlapsReview /></Suspense> },
        { path: "datasets/merge", element: <Suspense fallback={<TableSkeleton />}><DatasetMerge /></Suspense> },
        { path: "datasets/consensus/:pk", element: <Suspense fallback={<TableSkeleton />}><Consensus /></Suspense> },
        { path: "datasets/label-backups/:pk", element: <Suspense fallback={<TableSkeleton />}><LabelBackups /></Suspense> },
        { path: "training/report/:pk", element: <Suspense fallback={<TableSkeleton />}><TrainingReport /></Suspense> },
        { path: "training/crops/:pk", element: <Suspense fallback={<TableSkeleton />}><CropReview /></Suspense> },
        { path: "training/best-epoch/:pk", element: <Suspense fallback={<TableSkeleton />}><BestEpochStats /></Suspense> },
        { path: "datasets/inference/:pk", element: <Suspense fallback={<TableSkeleton />}><InferenceReport /></Suspense> },
        { path: "play/video/:pk", element: <Suspense fallback={<TableSkeleton />}><VideoPlay /></Suspense> },
        { path: "play/inference/:pk", element: <Suspense fallback={<TableSkeleton />}><InferencePlay /></Suspense> },
        { path: "play/vlm/:pk", element: <Suspense fallback={<TableSkeleton />}><VlmPlay /></Suspense> },
        { path: "video-segments/:pk", element: <Suspense fallback={<TableSkeleton />}><VideoSegments /></Suspense> },
        { path: "video-boxes/:pk", element: <Suspense fallback={<TableSkeleton />}><VideoBoxes /></Suspense> },
        { path: "label/:pk", element: <Suspense fallback={<TableSkeleton />}><ImageLabeller /></Suspense> },
        { path: "camera-live/:pk", element: <Suspense fallback={<TableSkeleton />}><CameraLive /></Suspense> },
        { path: "video-evals/:pk/watch", element: <Suspense fallback={<TableSkeleton />}><VideoEvalWatch /></Suspense> },
        { path: "video-evals/compare", element: <Suspense fallback={<TableSkeleton />}><VideoEvalCompare /></Suspense> },
        { path: "benchmarks/report/:pk", element: <Suspense fallback={<TableSkeleton />}><BenchmarkReport /></Suspense> },
        { path: "benchmarks/compare", element: <Suspense fallback={<TableSkeleton />}><BenchmarkCompare /></Suspense> },
        { path: "vlm/runs/:pk", element: <Suspense fallback={<TableSkeleton />}><VlmRunReport /></Suspense> },
        { path: "vlm/reviews/:pk", element: <Suspense fallback={<TableSkeleton />}><VlmReview /></Suspense> },
        { path: "genaug/builds/:pk", element: <Suspense fallback={<TableSkeleton />}><GenaugBuild /></Suspense> },
        { path: "synth/runs/:pk", element: <Suspense fallback={<TableSkeleton />}><SynthRun /></Suspense> },
        { path: "synth/generate", element: <Suspense fallback={<TableSkeleton />}><SynthGenerate /></Suspense> },
        { path: "synth/score", element: <Suspense fallback={<TableSkeleton />}><SynthScore /></Suspense> },
        { path: "synth/jobs/:pk", element: <Suspense fallback={<TableSkeleton />}><SynthJob /></Suspense> },
        // The Generate / Score lists' "New" button and rows open the launch forms and the job page.
        { path: "synthetic/synthgen.generationjob/new", element: <Suspense fallback={<TableSkeleton />}><SynthGenerate /></Suspense> },
        { path: "synthetic/synthgen.scoringjob/new", element: <Suspense fallback={<TableSkeleton />}><SynthScore /></Suspense> },
        { path: "synthetic/synthgen.generationjob/:pk", element: <Suspense fallback={<TableSkeleton />}><SynthJob /></Suspense> },
        { path: "synthetic/synthgen.scoringjob/:pk", element: <Suspense fallback={<TableSkeleton />}><SynthJob /></Suspense> },
        { path: "models/preview", element: <Suspense fallback={<TableSkeleton />}><ModelPreview /></Suspense> },
        { path: "hard-images", element: <Suspense fallback={<TableSkeleton />}><HardImages /></Suspense> },
        { path: "evals/compare", element: <Suspense fallback={<TableSkeleton />}><EvalCompare /></Suspense> },
        { path: "evals/head-to-head", element: <Suspense fallback={<TableSkeleton />}><HeadToHead /></Suspense> },
        { path: "video-evals/:pk", element: <Suspense fallback={<TableSkeleton />}><VideoEvalAnalytics /></Suspense> },
        { path: ":area/data-machine", element: <Suspense fallback={<TableSkeleton />}><DataMachine /></Suspense> },
        { path: ":area", element: <AreaIndex /> },
        { path: ":area/:resource", element: <ResourceListPage /> },
        { path: ":area/:resource/new", element: <ResourceFormPage /> },
        { path: ":area/:resource/:pk", element: <ResourceDetailPage /> },
        { path: ":area/:resource/:pk/edit", element: <ResourceFormPage /> },
        { path: "*", element: <NotFound /> },
      ],
    },
  ],
  { basename: "/app" },
)

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <QueryClientProvider client={queryClient}>
      <TooltipProvider delayDuration={300}>
        <RouterProvider router={router} />
        <Toaster position="bottom-right" />
      </TooltipProvider>
    </QueryClientProvider>
  </StrictMode>,
)
