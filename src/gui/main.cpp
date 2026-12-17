#include <QGuiApplication>
#include<QQmlApplicationEngine>
#include <QQmlContext>
#include "AnalysisController.h"

int main(int argc,char* argv[]){
    QGuiApplication app(argc,argv);

    AnalysisController controller;

    QQmlApplicationEngine engine;

    engine.rootContext()->setContextProperty("controller",&controller);
    engine.loadFromModule("ExampleUi","Main");
    return app.exec();
}