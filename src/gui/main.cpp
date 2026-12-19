#include <QGuiApplication>
#include<QQmlApplicationEngine>
#include <QVariant>
#include <QQuickStyle>
#include "AnalysisController.h"

int main(int argc,char* argv[]){
    QGuiApplication app(argc,argv);
    QQuickStyle::setStyle("Basic");

    AnalysisController controller;

    QQmlApplicationEngine engine;

    engine.setInitialProperties({{"controller", QVariant::fromValue(&controller)}});
    engine.loadFromModule("ExampleUi","Main");
    if (engine.rootObjects().isEmpty()) {
        return -1;
    }
    return app.exec();
}