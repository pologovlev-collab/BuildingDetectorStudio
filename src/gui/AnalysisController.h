#pragma once

#include <QObject>
#include <QString>
#include <QUrl>
#include <QFutureWatcher>
#include "BuildingAnalyzer.h"

class AnalysisController : public QObject {
    Q_OBJECT
    Q_PROPERTY(int modelIndex READ modelIndex WRITE setModelIndex NOTIFY modelChanged)

    Q_PROPERTY(QString weightsPath READ weightsPathNOTIFY modelChanged)

    Q_PROPERTY(bool modelAvailable READ modelAvailable NOTIFY modelChanged)

    Q_PROPERTY(bool busy READ busy NOTIFY stateChanged)

    Q_PROPERTY(QString status READ status NOTIFY stateChanged)

    Q_PROPERTY(int buildingCount READ buildingCount NOTIFY stateChanged)

    private:
        int madeIndex_=1;
        bool busy_=false;
        QString status_="Готов к работе";

        cv::Mat ariginal_;
        AnalysisResult result_;
        struct JobResult {
            cv::Mat image;
            AnalysisResult analysis;
            QString error;
        };

        QFutureWatcher<JobResult> watcher_;

    public:
        explicit AnalysisController(QObject *parent = nullptr);
        ~AnalysisController() = default;

        int modelIndex() const;
        void setModelIndex(int index);

        QString weightsPath() const;
        bool modelAvailable() const;
        bool useBatchNorm() const;

        bool busy() const;
        QString status() const;
        int buildingCount() const;

        Q_INVOKABLE void analyze(const QUrl& imageUrl,bool useCuda);
        Q_INVOKABLE void clearResults();

        Q_SIGNAL void modelChanged();
        Q_SIGNAL void stateChanged();
        
}