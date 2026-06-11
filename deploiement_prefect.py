import asyncio
from prefect import aserve
from prefect.client.schemas.schedules import CronSchedule

from pipeline_prefect import flow_all, flow_train, flow_evaluate


async def main():

    # flow all → chaque jour à 02h00
    deploy_all = await flow_all.ato_deployment(
        name="ml-pipeline-all",
        tags=["mlops", "full-pipeline"],
        schedule=CronSchedule(cron="0 3 * * *", timezone="Africa/Tunis"),
    )

    # flow train → chaque jour à 03h00
    deploy_train = await flow_train.ato_deployment(
        name="ml-pipeline-train",
        tags=["mlops"],
    )

    # flow evaluate → chaque jour à 04h00
    deploy_evaluate = await flow_evaluate.ato_deployment(
        name="ml-pipeline-evaluate",
        tags=["mlops"],
    )


    await aserve(deploy_all, deploy_train, deploy_evaluate)


if __name__ == "__main__":
    asyncio.run(main())